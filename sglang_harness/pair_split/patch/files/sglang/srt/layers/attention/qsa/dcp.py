"""SGLANG_PAIR_SPLIT: slot ownership and CPU references for main-KV QSA DCP.

The compressed indexer and MTP draft remain replicated. Only a target runner
with SGLANG_QSA_DCP=1 and DCP=2 calls these functions in production.
"""

from __future__ import annotations

import os

import torch


def qsa_dcp_requested() -> bool:
    return os.environ.get("SGLANG_QSA_DCP") == "1"


def remap_write_slots(slots: torch.Tensor, rank: int):
    """Return physical locations and a mask. RoPE positions are not inputs.

    Slot 0 is the allocator's padding page, so padded rows never write it.
    A peer or negative location uses safe row 0 with its write mask cleared.
    """
    if rank not in (0, 1) or slots.ndim != 1:
        raise ValueError("QSA DCP writes require rank 0/1 and a flat slot tensor")
    mask = (slots > 0) & (slots.remainder(2) == rank)
    physical = torch.div(slots.clamp_min(0), 2, rounding_mode="floor")
    return torch.where(mask, physical, torch.zeros_like(physical)), mask


def local_selected_slots(
    logical_indices, req_to_token, row_requests, row_lengths, rank
):
    """CPU/device reference for the graph selection kernel; retain all columns."""
    if rank not in (0, 1):
        raise ValueError("QSA DCP rank must be 0 or 1")
    width = req_to_token.shape[1]
    valid = (logical_indices >= 0) & (logical_indices < row_lengths[:, None])
    valid = valid & (logical_indices < width)
    safe = logical_indices.clamp(0, max(width - 1, 0)).long()
    virtual = req_to_token[row_requests.long()[:, None], safe]
    valid = valid & (virtual > 0) & (virtual.remainder(2) == rank)
    slots = torch.where(valid, virtual // 2, -1).to(torch.int32)
    counts = valid.sum(1, dtype=torch.int32)
    cu_k = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    return slots, counts, cu_k


def sparse_attention_lse_reference(q, k, v, slots, scale):
    """Sparse GQA with FP32 output and natural-log log-sum-exp (LSE).

    LSE is the logarithm of the sum of exponentials of attention scores.
    It gives the relative weight of a shard during the cross-rank merge.
    Empty shards return zero output and negative-infinity LSE.
    """
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("QSA DCP expects Q/K/V with shape [tokens, heads, dim]")
    if slots.ndim != 2 or slots.shape[0] != q.shape[0]:
        raise ValueError("QSA DCP selection rows must match query rows")
    if q.shape[1] % k.shape[1] or q.shape[2] != k.shape[2]:
        raise ValueError("QSA DCP head geometry does not match")
    output = torch.zeros(q.shape, device=q.device, dtype=torch.float32)
    lse = torch.full(q.shape[:2], -torch.inf, device=q.device, dtype=torch.float32)
    repeats = q.shape[1] // k.shape[1]
    for row in range(q.shape[0]):
        selected = slots[row, slots[row] >= 0].long()
        if not selected.numel():
            continue
        keys = k.index_select(0, selected).float().repeat_interleave(repeats, 1)
        values = v.index_select(0, selected).float().repeat_interleave(repeats, 1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys) * scale
        lse[row] = torch.logsumexp(scores, dim=-1)
        output[row] = torch.einsum("hk,khd->hd", scores.softmax(-1), values)
    return output, lse


def merge_partial_states(outputs, lses):
    """FP32 reference merge, including one or two empty shards."""
    if outputs.shape[:-1] != lses.shape or outputs.shape[0] == 0:
        raise ValueError("QSA DCP partial state shapes do not match")
    lses = torch.where(torch.isfinite(lses), lses.float(), -torch.inf)
    maximum = lses.amax(0)
    safe_max = torch.where(torch.isfinite(maximum), maximum, 0.0)
    weights = torch.exp(lses - safe_max[None])
    total = weights.sum(0)
    safe_out = torch.where(weights[..., None] > 0, outputs.float(), 0.0)
    merged = (safe_out * weights[..., None]).sum(0) / total.clamp_min(1e-38)[..., None]
    merged_lse = torch.where(total > 0, safe_max + total.clamp_min(1e-38).log(), -torch.inf)
    return merged, merged_lse


def a2a_buffer_shape(rows: int, local_heads: int, head_dim: int):
    """The existing a2a packs one FP32 LSE column after each FP32 output."""
    if min(rows, local_heads, head_dim) < 1:
        raise ValueError("QSA DCP a2a dimensions must be positive")
    return (2, rows, local_heads, head_dim + 1)


def dcp_a2a_lse_reduce_cpu(output, lse, group):
    """CPU stand-in for the existing packed a2a, for two-process gloo tests."""
    n = group.world_size
    rows, heads, dim = output.shape
    if n != 2 or heads % n:
        raise ValueError("QSA DCP requires two ranks and evenly split query heads")
    local_heads = heads // n
    send = torch.empty((n, rows, local_heads, dim + 1), dtype=torch.float32)
    send[..., :dim] = output.float().view(rows, n, local_heads, dim).permute(1, 0, 2, 3)
    send[..., dim] = lse.float().view(rows, n, local_heads).permute(1, 0, 2)
    recv = torch.empty_like(send)
    group.all_to_all_single(recv.reshape(-1), send.reshape(-1))
    return merge_partial_states(recv[..., :dim], recv[..., dim])[0]
