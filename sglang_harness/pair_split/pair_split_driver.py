#!/usr/bin/env python3
"""Run pair_split CPU checks and build the reproducible install archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import install  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest() -> dict:
    manifest, _raw = install.load_manifest(ROOT / "patch" / "manifest.json")
    if manifest.get("component") != "pair_split":
        raise RuntimeError("Patch manifest component differs")
    composition = manifest.get("runtime_composition", {})
    if composition.get("source_component") != "runtime":
        raise RuntimeError("Runtime source component differs")
    patch_set = composition.get("runtime_patch_set", {})
    overlay = composition.get("runtime_overlay", {})
    if patch_set.get("schema") != "sglang-runtime-patches-v1":
        raise RuntimeError("Runtime patch schema differs")
    if overlay.get("schema") != "sglang-kernel-v3-upgrade-v1":
        raise RuntimeError("Runtime overlay schema differs")
    for row in manifest["files"]:
        relative = install._safe_relative(row["path"])
        payload = ROOT / "patch" / "files" / Path(*relative.parts)
        if digest(payload) != row["after_sha256"]:
            raise RuntimeError(f"Patch file differs from manifest: {row['path']}")
    return manifest


def refresh_manifest_hashes() -> dict:
    manifest, _raw = install.load_manifest(ROOT / "patch" / "manifest.json")
    for row in manifest["files"]:
        payload = ROOT / "patch" / "files" / Path(*install._safe_relative(row["path"]).parts)
        row["after_sha256"] = digest(payload)
    path = ROOT / "patch" / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return verify_manifest()


def build_archive(destination: Path) -> str:
    files = [ROOT / "install.py", ROOT / "pair_split_driver.py", ROOT / "requirements-cpu.txt"]
    files.extend(sorted((ROOT / "tests").rglob("*.py")))
    files.extend(sorted((ROOT / "notes").glob("*.md")))
    files.extend(sorted((ROOT / "tools").glob("*.py")))
    manifest_path = ROOT / "patch" / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Patch manifest is missing")
    manifest, _raw = install.load_manifest(manifest_path)
    patch_files = [ROOT / "patch" / "files" / Path(*install._safe_relative(row["path"]).parts)
                   for row in manifest["files"]]
    files.extend([manifest_path, *patch_files])
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = [path for path in files if path.is_file()]
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(set(files), key=lambda p: p.relative_to(ROOT).as_posix()):
            relative = path.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return digest(destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tests-only",
        action="store_true",
        help="Run the bundled CPU tests without a vendored base snapshot",
    )
    parser.add_argument("--skip-tests", action="store_true", help="Do not run CPU tests")
    parser.add_argument("--archive", type=Path, help="Build a deterministic patch archive at this path")
    args = parser.parse_args(argv)
    if not args.skip_tests:
        (ROOT / "scratch").mkdir(exist_ok=True)
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT,
            check=False,
        )
        if result.returncode:
            return result.returncode
    if args.tests_only:
        print("SGLANG_PAIR_SPLIT_CPU_TESTS_ONLY_OK")
        return 0
    manifest = refresh_manifest_hashes()
    print(f"SGLANG_PAIR_SPLIT_MANIFEST_SHA256 {digest(ROOT / 'patch' / 'manifest.json')}")
    print(f"SGLANG_PAIR_SPLIT_MANIFEST_FILES {len(manifest['files'])}")
    if args.archive:
        archive_sha = build_archive(args.archive)
        print(f"SGLANG_PAIR_SPLIT_ARCHIVE {args.archive.resolve()} {archive_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
