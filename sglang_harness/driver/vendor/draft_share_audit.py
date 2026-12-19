#!/usr/bin/env python3
"""Compare selected safetensors without loading tensors into memory.

Reads only the safetensors header, then hashes each selected data range in
bounded chunks. The target may be a sharded Hugging Face checkpoint directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import struct
from pathlib import Path
from typing import Any

DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E4M3FN": 1,
    "F8_E4M3FNUZ": 1, "F8_E5M2": 1, "F8_E5M2FNUZ": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
DEFAULT_TENSORS = ("model.embed_tokens.weight", "lm_head.weight")


class SafetensorsError(ValueError):
    pass


def read_header(path: Path) -> tuple[dict[str, Any], int, int]:
    """Return header, data start, and file size with strict bounds checks."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise SafetensorsError(f"{path}: missing 8-byte header length")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > size - 8:
            raise SafetensorsError(f"{path}: invalid header length {header_len}")
        raw = stream.read(header_len)
    try:
        header = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"{path}: invalid JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsError(f"{path}: header is not an object")
    return header, 8 + header_len, size


def tensor_metadata(path: Path, name: str) -> tuple[dict[str, Any], int, int]:
    header, data_start, file_size = read_header(path)
    item = header.get(name)
    if not isinstance(item, dict):
        raise SafetensorsError(f"{path}: tensor {name!r} is missing")
    try:
        dtype = item["dtype"]
        shape = item["shape"]
        begin, end = item["data_offsets"]
    except (KeyError, TypeError, ValueError) as exc:
        raise SafetensorsError(f"{path}: invalid metadata for {name!r}") from exc
    if dtype not in DTYPE_BYTES or not isinstance(shape, list) or any(
        not isinstance(dim, int) or dim < 0 for dim in shape
    ):
        raise SafetensorsError(f"{path}: invalid dtype or shape for {name!r}")
    expected = math.prod(shape) * DTYPE_BYTES[dtype]
    if not isinstance(begin, int) or not isinstance(end, int) or begin < 0 or end < begin:
        raise SafetensorsError(f"{path}: invalid data offsets for {name!r}")
    if end - begin != expected or data_start + end > file_size:
        raise SafetensorsError(
            f"{path}: byte range for {name!r} is {end - begin}, expected {expected}"
        )
    return {"tensor": name, "shape": shape, "dtype": dtype,
            "byte_count": expected}, data_start + begin, data_start + end


def hash_range(path: Path, start: int, end: int, chunk_bytes: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            offset = start
            while offset < end:
                stop = min(end, offset + chunk_bytes)
                digest.update(mapped[offset:stop])
                offset = stop
    return digest.hexdigest()


def checkpoint_tensor_files(checkpoint: Path) -> dict[str, Path]:
    """Map tensor names to files from an index or a single safetensors file."""
    if checkpoint.is_file():
        return {"*": checkpoint}
    if not checkpoint.is_dir():
        raise SafetensorsError(f"checkpoint path does not exist: {checkpoint}")
    indexes = [checkpoint / "model.safetensors.index.json", checkpoint / "model.safetensors.index"]
    index_path = next((p for p in indexes if p.is_file()), None)
    if index_path:
        try:
            index = json.loads(index_path.read_text())
            weight_map = index["weight_map"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise SafetensorsError(f"invalid index {index_path}: {exc}") from exc
        if not isinstance(weight_map, dict):
            raise SafetensorsError(f"invalid weight_map in {index_path}")
        return {name: checkpoint / shard for name, shard in weight_map.items()}
    files = sorted(checkpoint.glob("*.safetensors"))
    if len(files) == 1:
        return {"*": files[0]}
    raise SafetensorsError(f"expected a model.safetensors.index.json or one safetensors file in {checkpoint}")


def resolve_tensor(files: dict[str, Path], requested: str) -> tuple[str, Path]:
    if requested in files:
        return requested, files[requested]
    suffix = ".".join(requested.split(".")[-2:])
    candidates = [(name, path) for name, path in files.items()
                  if name != "*" and name.endswith(suffix)]
    if len(candidates) == 1:
        return candidates[0]
    # For a single file, inspect its header to find a unique canonical suffix.
    if "*" in files:
        path = files["*"]
        header, _, _ = read_header(path)
        candidates = [(name, path) for name in header
                      if name != "__metadata__" and name.endswith(suffix)]
        if len(candidates) == 1:
            return candidates[0]
    names = [name for name, _ in candidates]
    raise SafetensorsError(f"could not resolve {requested!r}; candidates={names}")


def audit_pair(target: Path, draft: Path, tensor_names=DEFAULT_TENSORS,
               chunk_bytes: int = 8 * 1024 * 1024) -> dict[str, Any]:
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    target_files = checkpoint_tensor_files(target)
    draft_files = checkpoint_tensor_files(draft)
    results = []
    for requested in tensor_names:
        target_name, target_file = resolve_tensor(target_files, requested)
        draft_name, draft_file = resolve_tensor(draft_files, requested)
        target_meta, target_start, target_end = tensor_metadata(target_file, target_name)
        draft_meta, draft_start, draft_end = tensor_metadata(draft_file, draft_name)
        target_hash = hash_range(target_file, target_start, target_end, chunk_bytes)
        draft_hash = hash_range(draft_file, draft_start, draft_end, chunk_bytes)
        same_metadata = all(target_meta[k] == draft_meta[k]
                            for k in ("shape", "dtype", "byte_count"))
        results.append({
            "requested_tensor": requested,
            "target": {**target_meta, "file": str(target_file), "sha256": target_hash},
            "draft": {**draft_meta, "file": str(draft_file), "sha256": draft_hash},
            "metadata_equal": same_metadata,
            "bytes_equal": same_metadata and target_hash == draft_hash,
        })
    return {"format": "sglang_draft_share_audit_v1", "chunk_bytes": chunk_bytes,
            "all_bytes_equal": all(row["bytes_equal"] for row in results),
            "tensors": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True,
                        help="target checkpoint file or sharded checkpoint directory")
    parser.add_argument("--draft", type=Path, required=True,
                        help="draft checkpoint file or directory (for example mtp-dense.safetensors)")
    parser.add_argument("--tensor", action="append", dest="tensors",
                        help="tensor name or canonical suffix (repeatable; defaults to embed and head)")
    parser.add_argument("--chunk-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--output", type=Path,
                        help="optional JSON output path; stdout is always written")
    args = parser.parse_args()
    result = audit_pair(args.target, args.draft, args.tensors or DEFAULT_TENSORS,
                        args.chunk_bytes)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0 if result["all_bytes_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
