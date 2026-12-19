#!/usr/bin/env python3
"""Apply source-pinned pre-KV hooks to the canonical model runner."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PAIR_SPLIT_MANIFEST = ROOT.parent / "pair_split" / "patch" / "manifest.json"
EXPECTED_SHA256 = "fcc37f6681d31687b84c17acc2a2535e07ddd83ccc6c7b3f4ecf0c14f6e0be04"

INT3_ANCHOR = """        prepare_moe_topk(
            model=self.model,
            model_config=self.model_config,
            server_args=self.server_args,
            moe_ep_size=self.ps.moe_ep_size,
            moe_ep_rank=self.ps.moe_ep_rank,
        )
"""
INT3_HOOK = INT3_ANCHOR + """
        # SGLANG: reserve the target INT3 workspaces before KV pool sizing.
        if (
            self.device == "cuda"
            and not self.is_draft_worker
            and os.environ.get("SGLANG_INT3_PERSISTENT_WORKSPACE") == "1"
        ):
            from sglang_int3.workspace import reserve_persistent_workspace

            self.int3_workspace_reservation = reserve_persistent_workspace(
                self.model, max_chunk=2048, max_running=32
            )
            logger.info(
                "SGLANG_INT3_PERSISTENT_WORKSPACE_PRE_KV %s",
                self.int3_workspace_reservation,
            )
"""

KV_ANCHOR = """        self.init_kv_cache_configurator()
        result = self.kv_cache_configurator.configure(
            pre_model_load_memory=self.pre_model_load_memory
        )
"""
KV_HOOK = """        self.init_kv_cache_configurator()
        # SGLANG: hold a temporary reserve while the KV profiler chooses its
        # pool size. Free it as soon as profiling ends. This is not persistent.
        reserve_mb = int(os.environ.get("SGLANG_KV_AUX_RESERVE_MB", "0"))
        if reserve_mb < 0:
            raise ValueError("SGLANG_KV_AUX_RESERVE_MB must be non-negative")
        reserve = None
        if reserve_mb:
            if self.device != "cuda":
                raise RuntimeError("SGLANG KV auxiliary reserve requires CUDA")
            reserve = torch.empty(
                (reserve_mb * 1024 * 1024,), dtype=torch.uint8, device=self.device
            )
            torch.cuda.synchronize(self.device)
            logger.info("SGLANG_KV_AUX_RESERVE_HELD bytes=%d", reserve.numel())
        try:
            result = self.kv_cache_configurator.configure(
                pre_model_load_memory=self.pre_model_load_memory
            )
        finally:
            if reserve is not None:
                reserve_bytes = reserve.numel()
                del reserve
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
                logger.info("SGLANG_KV_AUX_RESERVE_RELEASED bytes=%d", reserve_bytes)
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def patch_text(source: str) -> str:
    if "SGLANG_INT3_PERSISTENT_WORKSPACE_PRE_KV" in source or "SGLANG_KV_AUX_RESERVE_HELD" in source:
        raise ValueError("one or both SGLANG hooks already exist; refusing duplicate patch")
    if source.count(INT3_ANCHOR) != 1:
        raise ValueError("INT3 insertion anchor must occur exactly once")
    if source.count(KV_ANCHOR) != 1:
        raise ValueError("KV configure anchor must occur exactly once")
    result = source.replace(INT3_ANCHOR, INT3_HOOK, 1).replace(KV_ANCHOR, KV_HOOK, 1)
    ast.parse(result)
    return result


def validate_source_pin() -> str:
    manifest = json.loads(PAIR_SPLIT_MANIFEST.read_text())
    row = next((item for item in manifest.get("files", [])
                if item.get("path") == "sglang/srt/model_executor/model_runner.py"), None)
    actual = row.get("after_sha256") if row else None
    if actual != EXPECTED_SHA256:
        raise RuntimeError(
            f"Pair-split model runner pin differs: expected {EXPECTED_SHA256}, got {actual}"
        )
    return actual


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", type=Path, help="Installed R2 model_runner.py path")
    ap.add_argument("--receipt-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="Validate patch without writing")
    args = ap.parse_args()

    validate_source_pin()
    target = args.target.resolve(strict=True)
    before_sha = sha256(target)
    if before_sha != EXPECTED_SHA256:
        raise SystemExit(f"refusing source SHA {before_sha}; expected the exact pinned model-runner SHA {EXPECTED_SHA256}")

    original = target.read_text()
    patched = patch_text(original)
    after_sha = hashlib.sha256(patched.encode()).hexdigest()
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN_OK", "target": str(target), "before_sha256": before_sha,
                          "after_sha256": after_sha, "hooks": ["INT3 persistent workspace", "temporary KV auxiliary reserve"]}, indent=2))
        return 0

    receipt_dir = args.receipt_dir.resolve()
    receipt_dir.mkdir(parents=True, exist_ok=True)
    backup = receipt_dir / f"model_runner.py.before-{before_sha}.bak"
    if backup.exists():
        raise SystemExit(f"backup already exists; refusing overwrite: {backup}")
    shutil.copy2(target, backup)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(patched)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    actual_after_sha = sha256(target)
    if actual_after_sha != after_sha:
        shutil.copy2(backup, target)
        raise SystemExit("post-write hash mismatch; restored backup")
    receipt = {
        "status": "APPLIED",
        "timestamp_et": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        "target": str(target),
        "source_receipt": str(PAIR_SPLIT_MANIFEST),
        "source_sha256_expected": EXPECTED_SHA256,
        "source_sha256_before": before_sha,
        "source_sha256_after": actual_after_sha,
        "backup": str(backup),
        "hooks": [
            {"name": "INT3 persistent workspace", "location": "after prepare_moe_topk; before KV setup", "guard": "CUDA target worker and SGLANG_INT3_PERSISTENT_WORKSPACE=1", "shape": {"max_chunk": 2048, "max_running": 32}},
            {"name": "temporary KV auxiliary reserve", "location": "around KV configure", "guard": "SGLANG_KV_AUX_RESERVE_MB > 0", "bytes_from_env": True, "released_after_configure": True},
        ],
    }
    (receipt_dir / "model_runner_pre_kv_patch.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
