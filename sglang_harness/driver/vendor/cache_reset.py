"""Optional completion fence before SGLang clears HiCache pools."""

from __future__ import annotations

import os
import logging


logger = logging.getLogger(__name__)


def drain_cache_before_reset(cache) -> bool:
    """Wait for local device copies before an opted-in cache reset."""
    if os.environ.get("SGLANG_HICACHE_DRAIN_ON_RESET") != "1":
        return False

    controller = getattr(cache, "cache_controller", None)
    if (bool(getattr(cache, "enable_storage", False))
            or bool(getattr(controller, "enable_storage", False))):
        raise RuntimeError(
            "SGLANG_HICACHE_DRAIN_ON_RESET supports in-memory HiCache only"
        )

    import torch

    torch.cuda.synchronize()
    logger.warning("SGLANG_RESET_DRAIN device_fence_complete=true")
    return True
