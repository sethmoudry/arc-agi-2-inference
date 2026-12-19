#!/usr/bin/env python3
"""Check compact Mamba sources, phase-2 composition, and CPU behavior."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
HARNESS = ROOT.parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources() -> str:
    path = ROOT / "patch/manifest.json"
    manifest = json.loads(path.read_bytes())
    if manifest.get("component") != "compact_mamba" or manifest.get("schema_version") != 1:
        raise RuntimeError("Unsupported compact Mamba manifest")
    pair_path = HARNESS / "pair_split/patch/manifest.json"
    pair_manifest = json.loads(pair_path.read_bytes())
    if manifest["composition"]["pair_split_manifest_sha256"] != digest(pair_path):
        raise RuntimeError("The compact patch pins a different phase-2 manifest")
    pair_files = {row["path"]: row for row in pair_manifest["files"]}
    base_receipt = json.loads((ROOT / "base_receipt.json").read_bytes())
    if manifest["base"]["receipt_sha256"] != digest(ROOT / "base_receipt.json"):
        raise RuntimeError("The compact base receipt changed")
    for row in manifest["files"]:
        relative = row["path"]
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise RuntimeError("Unsafe patch path")
        source = ROOT / "patch/files" / relative
        if digest(source) != row["after_sha256"]:
            raise RuntimeError(f"Compact payload hash differs: {relative}")
        compile(source.read_bytes(), str(source), "exec")
        if relative in pair_files and row["before_sha256"] != pair_files[relative]["after_sha256"]:
            raise RuntimeError(f"Compact preimage is not phase 2: {relative}")
        if row["before_sha256"] is not None:
            before = ROOT / "tests/fixtures/base" / relative
            if digest(before) != row["before_sha256"]:
                raise RuntimeError(f"Compact base fixture hash differs: {relative}")
            if base_receipt["files"][relative] != row["before_sha256"]:
                raise RuntimeError(f"Compact base receipt differs: {relative}")
    for row in manifest["dependencies"]:
        fixture = ROOT / "tests/fixtures/dependencies" / row["path"]
        if digest(fixture) != row["sha256"]:
            raise RuntimeError(f"Dependency fixture hash differs: {row['path']}")
    for row in pair_manifest["files"]:
        source = HARNESS / "pair_split/patch/files" / row["path"]
        if digest(source) != row["after_sha256"]:
            raise RuntimeError(f"Phase-2 payload hash differs: {row['path']}")
        compile(source.read_bytes(), str(source), "exec")
    return digest(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    manifest_sha = verify_sources()
    if not args.skip_tests:
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "compact_mamba/tests", "-v"],
            cwd=HARNESS,
            check=False,
        )
        if result.returncode:
            return result.returncode
    print(f"MAMBA_COMPACT_MANIFEST_SHA256 {manifest_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
