"""SGLANG_PAIR_SPLIT main-KV QSA DCP kernels. No unguarded callers in the runtime.

Selected columns keep their original order and width (including QSA's tail).
Peer columns become -1, so no sort or host-dependent compact size is needed.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.qsa.sparse_attn import (
    _e4m3_bits_to_bf16,
    _fa2_prefix_sum,
)


@triton.jit
def _dcp_selection(
    indices, req_to_token, requests, lengths, row_to_batch,
    slots, counts,
    REQ_STRIDE: tl.constexpr, REQ_WIDTH: tl.constexpr,
    IDX_STRIDE: tl.constexpr, SLOT_STRIDE: tl.constexpr,
    TOPK: tl.constexpr, RANK: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    batch = tl.load(row_to_batch + row).to(tl.int64)
    req = tl.load(requests + batch).to(tl.int64)
    length = tl.load(lengths + batch)
    cols = tl.arange(0, BLOCK)
    logical = tl.load(indices + row * IDX_STRIDE + cols, mask=cols < TOPK, other=-1)
    valid = (cols < TOPK) & (logical >= 0) & (logical < length) & (logical < REQ_WIDTH)
    virtual = tl.load(
        req_to_token + req * REQ_STRIDE + tl.where(valid, logical, 0),
        mask=valid, other=0,
    ).to(tl.int64)
    owned = valid & (virtual > 0) & (virtual % 2 == RANK)
    tl.store(slots + row * SLOT_STRIDE + cols,
             tl.where(owned, virtual // 2, -1), mask=cols < TOPK)
    tl.store(counts + row, tl.sum(owned.to(tl.int32), 0))


def launch_dcp_selection(
    indices, req_to_token, requests, lengths, row_to_batch,
    slots, counts, cu_k, rank,
):
    """Refresh rank-local slots/counts/cu_k on device after indexer selection.

    This runs inside decode/verify graphs, once per QSA layer. The indexer can
    choose a different set at each layer, so counts cannot be refreshed before
    the forward computes its selections.
    """
    rows, topk = indices.shape
    if slots.shape != indices.shape or counts.numel() != rows or cu_k.numel() != rows + 1:
        raise ValueError("QSA DCP graph selection buffers have wrong shapes")
    if not rows:
        return
    _dcp_selection[(rows,)](
        indices, req_to_token, requests, lengths, row_to_batch, slots, counts,
        REQ_STRIDE=req_to_token.stride(0), REQ_WIDTH=req_to_token.shape[1],
        IDX_STRIDE=indices.stride(0), SLOT_STRIDE=slots.stride(0),
        TOPK=topk, RANK=rank, BLOCK=triton.next_power_of_2(topk), num_warps=8,
    )
    _fa2_prefix_sum[(1,)](
        counts, cu_k, rows, BLOCK_B=triton.next_power_of_2(rows), num_warps=8,
    )


@triton.jit
def _dcp_sparse_attention(
    q, k, v, slots, output, lse,
    SCALE: tl.constexpr, TOPK: tl.constexpr,
    Q_ROW: tl.constexpr, Q_HEAD: tl.constexpr, Q_DIM: tl.constexpr,
    K_ROW: tl.constexpr, K_HEAD: tl.constexpr, K_DIM: tl.constexpr,
    V_ROW: tl.constexpr, V_HEAD: tl.constexpr, V_DIM: tl.constexpr,
    SLOT_ROW: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    FP8_E4M3: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    heads = kv_head * GROUP_SIZE + tl.arange(0, BLOCK_M)
    head_valid = tl.arange(0, BLOCK_M) < GROUP_SIZE
    dims = tl.arange(0, HEAD_DIM)
    query = tl.load(q + row * Q_ROW + heads[:, None] * Q_HEAD + dims[None, :] * Q_DIM,
                    mask=head_valid[:, None], other=0.0)
    maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    denominator = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
    columns = tl.arange(0, BLOCK_N)
    for start in range(tl.cdiv(TOPK, BLOCK_N)):
        cols = start * BLOCK_N + columns
        selected = tl.load(slots + row * SLOT_ROW + cols, mask=cols < TOPK, other=-1).to(tl.int64)
        valid = (cols < TOPK) & (selected >= 0)
        safe = tl.maximum(selected, 0)
        keys = tl.load(
            k + safe[None, :] * K_ROW + kv_head * K_HEAD + dims[:, None] * K_DIM,
            mask=valid[None, :], other=0,
        )
        values = tl.load(
            v + safe[:, None] * V_ROW + kv_head * V_HEAD + dims[None, :] * V_DIM,
            mask=valid[:, None], other=0,
        )
        if FP8_E4M3:
            keys = _e4m3_bits_to_bf16(keys)
            values = _e4m3_bits_to_bf16(values)
        keys = keys.to(query.dtype)
        values = values.to(query.dtype)
        scores = tl.dot(query, keys) * (SCALE * 1.4426950408889634)
        scores = tl.where(valid[None, :], scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        # A shard can start with any number of peer-only blocks. Avoid inf-inf
        # in both the rescale and softmax, and emit a true empty-shard state.
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.math.exp2(maximum - safe_max)
        probs = tl.math.exp2(scores - safe_max[:, None])
        accumulator = tl.dot(probs.to(values.dtype), values, accumulator * alpha[:, None])
        denominator = denominator * alpha + tl.sum(probs, 1)
        maximum = new_max
    result = accumulator / tl.maximum(denominator[:, None], 1.0e-30)
    natural_lse = tl.where(denominator > 0,
                          (maximum + tl.log2(tl.maximum(denominator, 1.0e-30))) * 0.6931471805599453,
                          -float("inf"))
    total_heads = NUM_KV_HEADS * GROUP_SIZE
    tl.store(output + (row * total_heads + heads[:, None]) * HEAD_DIM + dims[None, :],
             result, mask=head_valid[:, None])
    tl.store(lse + row * total_heads + heads, natural_lse, mask=head_valid)


def sparse_attention_lse(q, k, v, slots, scale):
    """Direct sparse gather for decode, verify, and chunked prefill with prefix.

    FP8 loads use the same E4M3 bit conversion as the existing compact path.
    The small N=16 tile fits SM89 shared memory with 12 gathered query heads.
    """
    rows, heads, dim = q.shape
    if heads % k.shape[1] or v.shape != k.shape or dim != k.shape[2]:
        raise ValueError("QSA DCP attention head geometry does not match")
    fp8 = k.dtype == torch.float8_e4m3fn
    if k.element_size() == 1 and not fp8:
        raise ValueError("QSA DCP phase 1 supports plain E4M3 FP8 or BF16/FP16 cache")
    output = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
    if not rows:
        return output, lse
    if fp8:
        k, v = k.view(torch.uint8), v.view(torch.uint8)
    group_size = heads // k.shape[1]
    _dcp_sparse_attention[(rows, k.shape[1])](
        q, k, v, slots, output, lse,
        SCALE=scale, TOPK=slots.shape[1],
        Q_ROW=q.stride(0), Q_HEAD=q.stride(1), Q_DIM=q.stride(2),
        K_ROW=k.stride(0), K_HEAD=k.stride(1), K_DIM=k.stride(2),
        V_ROW=v.stride(0), V_HEAD=v.stride(1), V_DIM=v.stride(2),
        SLOT_ROW=slots.stride(0), NUM_KV_HEADS=k.shape[1], GROUP_SIZE=group_size,
        HEAD_DIM=dim, BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=16, FP8_E4M3=fp8, num_warps=4, num_stages=2,
    )
    return output, lse


def warmup_qsa_dcp(runner):
    """JIT split-cache kernels and all three collectives before pool profiling."""
    from sglang.srt.layers.attention.qsa.dcp import a2a_buffer_shape
    from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
    from sglang.srt.layers.attention.qsa.dcp_indexer import gather_candidates
    from sglang.srt.layers.attention.qsa.dcp_indexer_kernels import packed_indexer_scores
    from sglang.srt.layers.dcp.comm import dcp_a2a_lse_reduce
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.dcp_group
    device = torch.device(runner.device)
    config = runner.model_config.hf_text_config
    profile = parse_qsa_profile(config)
    topk = profile.budget + profile.compress_ratio - 1
    dim = int(getattr(config, "head_dim", 256))
    local_heads = int(config.num_attention_heads) // parallel.attn_tp_size
    q = torch.zeros((1, local_heads, dim), dtype=runner.dtype, device=device)
    q = group.all_gather(q, dim=1).contiguous()
    k = torch.zeros((64, 1, dim), dtype=runner.kv_cache_dtype, device=device)
    v = torch.zeros_like(k)
    req = torch.arange(128, device=device, dtype=torch.int32)[None]
    indices = torch.full((1, topk), -1, device=device, dtype=torch.int32)
    indices[:, :4] = torch.arange(64, 68, device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.full((1,), 68, device=device, dtype=torch.int32)
    slots = torch.empty_like(indices)
    counts = torch.empty(1, device=device, dtype=torch.int32)
    cu_k = torch.empty(2, device=device, dtype=torch.int32)
    launch_dcp_selection(indices, req, requests, lengths, requests,
                         slots, counts, cu_k, parallel.attn_dcp_rank)
    output, lse = sparse_attention_lse(q, k, v, slots, dim ** -0.5)
    shape = a2a_buffer_shape(1, local_heads, dim)
    buffers = {name: torch.empty(shape, device=device, dtype=torch.float32)
               for name in ("send_combined", "recv_combined")}
    dcp_a2a_lse_reduce(output, lse, group, is_lse_base_on_e=True,
                       cuda_graph_buffers=buffers, comm_backend="a2a")
    # Prefill has four query heads; fused decode preparation pads to eight.
    # Compile both layouts and initialize NCCL's INT64 candidate exchange.
    index_cache = torch.zeros((16, 1, profile.head_dim), dtype=runner.dtype, device=device)
    pages = torch.ones((1, 1), dtype=torch.int32, device=device)
    positions = lengths - 1
    for padded_heads in (4, 8):
        index_q = torch.zeros((1, padded_heads, profile.head_dim), dtype=runner.dtype, device=device)
        packed = packed_indexer_scores(
            index_q, index_cache, pages, requests, positions, lengths,
            parallel.attn_dcp_rank, heads=4, topk=profile.budget // profile.compress_ratio,
        )
        local = torch.topk(packed, profile.budget // profile.compress_ratio,
                           dim=1, sorted=True).values
        gather_candidates(group, local, topk=profile.budget // profile.compress_ratio)
    torch.cuda.synchronize()
