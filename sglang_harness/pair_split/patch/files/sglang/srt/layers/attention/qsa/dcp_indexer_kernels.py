"""SGLANG_PAIR_SPLIT local compressed-cache scoring with packed INT64 output.

Virtual raw pages have 64 slots. Each page has 16 compressed groups, of
which this rank stores eight. Page IDs remain virtual; only the in-page
compressed group offset and the physical page stride shrink.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _dcp_indexer_scores(
    q, cache, pages, row_to_batch, positions, lengths, packed,
    Q_ROW: tl.constexpr, Q_HEAD: tl.constexpr, Q_DIM: tl.constexpr,
    K_ROW: tl.constexpr, K_DIM: tl.constexpr, PAGE_ROW: tl.constexpr,
    PAGES: tl.constexpr, LOCAL_GROUPS: tl.constexpr,
    PAGE_SIZE: tl.constexpr, RANK: tl.constexpr, HEADS: tl.constexpr,
    DIM: tl.constexpr, RATIO: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    local = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    group = local * 2 + RANK
    batch = tl.load(row_to_batch + row).to(tl.int64)
    length = tl.load(lengths + row)
    position = tl.load(positions + row)
    visible = tl.minimum(position + 1, length) // RATIO
    page_column = local // PAGE_SIZE
    page = tl.load(
        pages + batch * PAGE_ROW + page_column,
        mask=(local < LOCAL_GROUPS) & (page_column < PAGES), other=0,
    ).to(tl.int64)
    valid = (local < LOCAL_GROUPS) & (group < visible) & (page > 0)
    physical = page * PAGE_SIZE + local % PAGE_SIZE
    dims = tl.arange(0, DIM)
    heads = tl.arange(0, 16)
    query = tl.load(
        q + row * Q_ROW + heads[:, None] * Q_HEAD + dims[None, :] * Q_DIM,
        mask=heads[:, None] < HEADS, other=0,
    )
    keys = tl.load(
        cache + physical[None, :] * K_ROW + dims[:, None] * K_DIM,
        mask=valid[None, :], other=0,
    ).to(query.dtype)
    scores = tl.dot(query, keys)
    scores = tl.sum(tl.maximum(scores, 0.0), 0) * (DIM ** -0.5)
    # Positive IEEE FP32 bit patterns have the same order as their values.
    # Complemented IDs break equal-score ties in ascending global group order.
    valid = valid & (scores == scores) & (scores < float("inf"))
    scores = tl.where(scores == 0, 0.0, scores)
    bits = scores.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    key = (bits << 32) | ((~group.to(tl.int64)) & 0xFFFFFFFF)
    tl.store(packed + row * LOCAL_GROUPS + local,
             tl.where(valid, key, -1), mask=local < LOCAL_GROUPS)


def packed_indexer_scores(
    q, cache, page_table, row_to_batch, query_positions, lengths, rank,
    *, heads=4, topk=512,
):
    """Score rank-owned groups, without a full-size floating-point workspace.

    ``lengths`` has one value per query row. ``row_to_batch`` selects the
    page-table row, which is a sequence for prefill and a query for decode.
    Padding uses page zero, which must never supply a visible candidate.
    """
    if rank not in (0, 1) or heads != 4 or q.shape[-1] != 128:
        raise ValueError("QSA DCP indexer requires rank 0/1 and four 128D heads")
    if q.shape[1] < heads or cache.ndim != 3 or cache.shape[1:] != (1, 128):
        raise ValueError("QSA DCP indexer Q/cache shapes do not match the profile")
    rows = q.shape[0]
    if any(t.numel() != rows for t in (row_to_batch, query_positions, lengths)):
        raise ValueError("QSA DCP indexer metadata must have one value per query")
    page_size = 8
    local_groups = max(topk, page_table.shape[1] * page_size)
    output = torch.empty((rows, local_groups), dtype=torch.int64, device=q.device)
    if not rows:
        return output
    if q.is_cuda:
        _dcp_indexer_scores[(rows, triton.cdiv(local_groups, 32))](
            q, cache, page_table, row_to_batch, query_positions, lengths, output,
            Q_ROW=q.stride(0), Q_HEAD=q.stride(1), Q_DIM=q.stride(2),
            K_ROW=cache.stride(0), K_DIM=cache.stride(2),
            PAGE_ROW=page_table.stride(0), PAGES=page_table.shape[1],
            LOCAL_GROUPS=local_groups, PAGE_SIZE=page_size, RANK=rank,
            HEADS=heads, DIM=128, RATIO=4, BLOCK=32, num_warps=4,
        )
        return output

    # CPU reference uses the same physical addressing and packed order keys.
    from sglang.srt.layers.attention.qsa.dcp_indexer import pack_candidates

    local = torch.arange(local_groups, device=q.device, dtype=torch.int64)
    group = local * 2 + rank
    page_column = local // page_size
    if page_table.shape[1]:
        pages = page_table[row_to_batch.long()[:, None],
                           page_column.clamp_max(page_table.shape[1] - 1)[None]].long()
    else:
        pages = torch.zeros((rows, local_groups), dtype=torch.int64, device=q.device)
    visible = torch.minimum(query_positions + 1, lengths) // 4
    valid = ((page_column[None] < page_table.shape[1]) & (pages > 0)
             & (group[None] < visible[:, None]))
    slots = torch.where(valid, pages * page_size + local[None] % page_size, 0)
    keys = cache[slots, 0].float()
    scores = torch.einsum("rhd,rkd->rhk", q[:, :heads].float(), keys)
    scores = scores.relu().sum(1) * (128 ** -0.5)
    output.copy_(torch.where(valid, pack_candidates(scores, group), -1))
    return output
