"""Configure a local filesystem for SGLang Prometheus multiprocess metrics."""

from __future__ import annotations

import os
import tempfile
from collections.abc import MutableMapping


def configure_local_metrics(env: MutableMapping[str, str]) -> str | None:
    """Set a private /tmp directory when local metrics are explicitly enabled."""
    if env.get("SGLANG_LOCAL_METRICS") != "1":
        return None

    directory = tempfile.mkdtemp(prefix="sglang-metrics-", dir="/tmp")
    try:
        env["PROMETHEUS_MULTIPROC_DIR"] = directory
    except BaseException:
        try:
            os.rmdir(directory)
        except OSError:
            pass
        raise
    return directory
