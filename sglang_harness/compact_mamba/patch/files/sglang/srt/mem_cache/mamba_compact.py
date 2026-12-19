"""Opt-in two-state Mamba cache policy.

One live state and one checkpoint buffer belong to each running request.
Cached states can use spare slots. Admission reclaims completed host backups
and evictable cache states before it allocates the two request-owned slots.
"""

from __future__ import annotations

import os


def compact_mamba_enabled() -> bool:
    return os.environ.get("SGLANG_MAMBA_COMPACT_STATE") == "1"


def reclaim_compact_mamba(tree_cache, allocator, needed: int) -> None:
    """Drain local host writes only under slot pressure; never run a collective.

    The caller performs normal cache eviction after this returns. Waiting for
    these local copy events lets completed backup locks become evictable.
    It does not release any running request's state or any source COW pin.
    """
    if allocator.schedulable_available_size() >= needed:
        return
    if tree_cache.cache_controller is not None:
        tree_cache.writing_check(write_back=True)
