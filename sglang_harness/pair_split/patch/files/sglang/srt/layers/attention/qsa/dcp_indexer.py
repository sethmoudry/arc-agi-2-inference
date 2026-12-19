"""Packed candidate helpers for phase-2 QSA indexer DCP.

Each rank scores its owned compressed groups. These helpers keep a fixed
candidate width so the caller can gather candidates inside a CUDA graph.
Scores use the vLLM QSA convention: only finite scores participate, and the
caller clamps finite negative logits to zero before packing.
"""

from __future__ import annotations

import torch


_UINT32_MAX = 0xFFFFFFFF


def _broadcast_group_ids(group_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    if group_ids.dtype != torch.int64:
        raise TypeError("QSA candidate group IDs must be int64")
    if group_ids.device != scores.device:
        group_ids = group_ids.to(device=scores.device)
    while group_ids.ndim < scores.ndim:
        group_ids = group_ids.unsqueeze(0)
    try:
        return torch.broadcast_to(group_ids, scores.shape)
    except RuntimeError as exc:
        raise ValueError("QSA candidate group IDs do not match score shape") from exc


def pack_candidates(scores: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
    """Pack FP32 scores and IDs into orderable INT64 keys.

    Larger nonnegative FP32 scores sort first. The low 32 bits contain the
    complemented group ID, so smaller IDs sort first for equal scores. A
    negative key is invalid. This matches vLLM's exact FP32 bit packing.
    """
    if scores.dtype != torch.float32:
        raise TypeError("QSA candidate scores must be float32")
    if scores.ndim == 0:
        raise ValueError("QSA candidate scores must have at least one dimension")
    ids = _broadcast_group_ids(group_ids, scores)
    finite_nonnegative = torch.isfinite(scores) & (scores >= 0)
    safe_scores = torch.where(finite_nonnegative, scores, torch.zeros_like(scores))
    # Canonicalize -0.0 so it has the same order key as +0.0.
    safe_scores = torch.where(safe_scores == 0, torch.zeros_like(safe_scores), safe_scores)
    score_bits = safe_scores.contiguous().view(torch.int32).to(torch.int64) & _UINT32_MAX
    valid_ids = (ids >= 0) & (ids <= _UINT32_MAX)
    id_bits = (~ids) & _UINT32_MAX
    packed = (score_bits << 32) | id_bits
    valid = finite_nonnegative & valid_ids
    return torch.where(valid, packed, torch.full_like(packed, -1))


def _unpack_candidate_ids(packed: torch.Tensor) -> torch.Tensor:
    ids = (~(packed & _UINT32_MAX)) & _UINT32_MAX
    return torch.where(packed >= 0, ids, -1).to(torch.int32)


def merge_candidates(packed: torch.Tensor, topk: int = 512) -> torch.Tensor:
    """Return stable top-k group IDs from packed candidates.

    The packed order key sorts by score descending and group ID ascending.
    Invalid entries stay at the end and return as ``-1``. All operations use
    fixed tensor shapes, which keeps this path suitable for graph capture.
    """
    if packed.dtype != torch.int64 or packed.ndim != 2:
        raise ValueError("Packed QSA candidates must be an INT64 [rows, columns] tensor")
    if topk <= 0:
        raise ValueError("QSA candidate top-k must be positive")
    if packed.shape[1] < topk:
        padding = torch.full(
            (packed.shape[0], topk - packed.shape[1]),
            -1,
            dtype=torch.int64,
            device=packed.device,
        )
        packed = torch.cat((packed, padding), dim=1)
    selected = torch.topk(packed, topk, dim=1, largest=True, sorted=True).values
    return _unpack_candidate_ids(selected)


def local_candidates(
    logits: torch.Tensor,
    group_ids: torch.Tensor,
    visible_mask: torch.Tensor,
    topk: int = 512,
) -> torch.Tensor:
    """Return a fixed-width local top-k from visible QSA group scores.

    ``group_ids`` may have shape ``[columns]`` or ``[rows, columns]``. The
    visibility mask must broadcast to ``logits``. Finite negative logits are
    clamped to zero, as in vLLM's local QSA top-k. NaN and infinite logits,
    invisible groups, and invalid IDs produce padding keys.
    """
    if logits.dtype != torch.float32 or logits.ndim != 2:
        raise ValueError("QSA local logits must be float32 [rows, columns]")
    if topk <= 0:
        raise ValueError("QSA candidate top-k must be positive")
    try:
        visible = torch.broadcast_to(visible_mask.to(device=logits.device, dtype=torch.bool), logits.shape)
    except RuntimeError as exc:
        raise ValueError("QSA visible mask does not match logits shape") from exc
    ids = _broadcast_group_ids(group_ids, logits)
    finite = torch.isfinite(logits)
    scores = torch.where(finite, logits, torch.zeros_like(logits)).clamp_min(0)
    packed = pack_candidates(scores, ids)
    valid = visible & finite & (ids >= 0) & (ids <= _UINT32_MAX)
    packed = torch.where(valid, packed, torch.full_like(packed, -1))
    if packed.shape[1] < topk:
        padding = torch.full(
            (packed.shape[0], topk - packed.shape[1]),
            -1,
            dtype=torch.int64,
            device=packed.device,
        )
        packed = torch.cat((packed, padding), dim=1)
    return torch.topk(packed, topk, dim=1, largest=True, sorted=True).values


def gather_candidates(pair_group, packed: torch.Tensor, topk: int = 512) -> torch.Tensor:
    """Gather two ranks' packed candidates and return stable group IDs."""
    if packed.dtype != torch.int64 or packed.ndim != 2:
        raise ValueError("QSA pair candidates must be an INT64 [rows, top-k] tensor")
    if getattr(pair_group, "world_size", 2) != 2:
        raise ValueError("QSA indexer candidate exchange requires a two-rank group")
    gathered = pair_group.all_gather(packed.contiguous(), dim=1)
    if gathered.ndim != 2 or gathered.shape[0] != packed.shape[0]:
        raise RuntimeError("QSA candidate exchange changed the row count")
    return merge_candidates(gathered, topk=topk)

