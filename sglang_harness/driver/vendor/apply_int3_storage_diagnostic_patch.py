#!/usr/bin/env python3
"""Install an opt-in native INT3 storage and graph diagnostic."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import shutil
import tempfile

WORKSPACE = Path("sglang_int3/workspace.py")
HELPER = Path("sglang_int3/storage_diagnostic.py")
MARK = "# int3-storage-diagnostic overlay"
ANCHOR = """    with _LOCK:
        _WORKSPACES[key] = ws
"""
INSERT = ANCHOR + '''    # int3-storage-diagnostic overlay
    if backend == "native" and os.environ.get("SGLANG_INT3_STORAGE_DIAGNOSTIC") == "1":
        try:
            from .storage_diagnostic import run_native_storage_diagnostic
            run_native_storage_diagnostic(
                first, ws, topk, chunk_enabled,
                bool(getattr(getattr(first._sglang_int3_scheme,
                                     "moe_runner_config", None), "inplace", False)),
            )
        except Exception as exc:
            print("WARN int3_storage_diagnostic hook failed " + repr(exc), flush=True)
'''
SOURCE_HELPER = Path(__file__).resolve().parent / "int3_source" / "storage_diagnostic.py"


def patch_text(source: str) -> str:
    if MARK in source:
        ast.parse(source)
        return source
    if source.count(ANCHOR) != 1:
        raise ValueError("workspace insertion point is absent or ambiguous")
    patched = source.replace(ANCHOR, INSERT, 1)
    ast.parse(patched)
    return patched


def install(runtime_root: Path) -> None:
    runtime_root = Path(runtime_root)
    workspace = runtime_root / WORKSPACE
    helper = runtime_root / HELPER
    source = workspace.read_text()
    patched = patch_text(source)
    if not SOURCE_HELPER.is_file():
        raise FileNotFoundError(SOURCE_HELPER)
    helper.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=helper.parent,
                                     prefix=helper.name + ".", delete=False) as stream:
        stream.write(SOURCE_HELPER.read_text())
        helper_tmp = Path(stream.name)
    helper_tmp.replace(helper)
    if patched != source:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=workspace.parent,
                                         prefix=workspace.name + ".", delete=False) as stream:
            stream.write(patched)
            workspace_tmp = Path(stream.name)
        workspace_tmp.replace(workspace)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", type=Path, required=True)
    args = parser.parse_args()
    install(args.runtime_root)
    print("INT3 storage diagnostic installed")


if __name__ == "__main__":
    main()
