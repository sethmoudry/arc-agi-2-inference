#!/usr/bin/env python3
"""Create a draft checkpoint without the two target-shared dense tensors.

This tool uses only Python's standard library. It streams retained tensor
bytes to a new directory and records hashes for preserved expert tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any

SKIP_NAMES = {
    "language_model.embed_tokens.weight",
    "lm_head.weight",
}
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1,
    "F8_E4M3": 1, "F8_E4M3FN": 1, "F8_E4M3FNUZ": 1,
    "F8_E5M2": 1, "F8_E5M2FNUZ": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
CHUNK_BYTES = 8 * 1024 * 1024
MODEL_NAME = "qwen3-8-flash-next-mtp-int4"
SOURCE_MODEL = "RadixArk/Qwen3.8-Flash-Next-NVFP4"
SOURCE_REVISION = "7b719225"


class SafetensorsError(ValueError):
    pass


def load_header(path: Path) -> tuple[dict[str, Any], int, int]:
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise SafetensorsError(f"{path}: missing safetensors header length")
        header_bytes = struct.unpack("<Q", prefix)[0]
        if header_bytes == 0 or header_bytes > size - 8:
            raise SafetensorsError(f"{path}: invalid safetensors header length")
        raw = stream.read(header_bytes)
    try:
        header = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"{path}: invalid safetensors JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsError(f"{path}: header is not an object")
    data_start = 8 + header_bytes
    for name, item in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype, shape, (start, end) = item["dtype"], item["shape"], item["data_offsets"]
            expected = math.prod(shape) * DTYPE_BYTES[dtype]
        except (KeyError, TypeError, ValueError) as exc:
            raise SafetensorsError(f"{path}: invalid tensor header for {name!r}") from exc
        if (not isinstance(start, int) or not isinstance(end, int) or start < 0
                or end < start or end - start != expected or data_start + end > size):
            raise SafetensorsError(f"{path}: invalid byte range for {name!r}")
    return header, data_start, size


def tensor_sha256(path: Path, start: int, end: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(start)
        remaining = end - start
        while remaining:
            block = stream.read(min(CHUNK_BYTES, remaining))
            if not block:
                raise SafetensorsError(f"{path}: short read while hashing tensor")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def copy_range(src: Path, dst, start: int, end: int) -> None:
    with src.open("rb") as stream:
        stream.seek(start)
        remaining = end - start
        while remaining:
            block = stream.read(min(CHUNK_BYTES, remaining))
            if not block:
                raise SafetensorsError(f"{src}: short read while copying tensor")
            dst.write(block)
            remaining -= len(block)


def canonical_name(name: str) -> str:
    value = name
    for prefix in ("mtp.", "model."):
        if value.startswith(prefix):
            value = value[len(prefix):]
    return value


def transform_safetensors(src: Path, dst: Path) -> dict[str, Any]:
    header, data_start, _ = load_header(src)
    retained = {}
    expert_hashes = {}
    dropped = {}
    payload_len = 0
    # Hash the original expert bytes before rewriting offsets.
    for name, item in header.items():
        if name == "__metadata__":
            continue
        start, end = item["data_offsets"]
        if "expert" in name.lower():
            expert_hashes[name] = tensor_sha256(src, data_start + start, data_start + end)
        if canonical_name(name) in SKIP_NAMES:
            dropped[name] = {"dtype": item["dtype"], "shape": item["shape"],
                             "byte_count": end - start,
                             "sha256": tensor_sha256(src, data_start + start, data_start + end)}
        else:
            byte_count = end - start
            retained[name] = (item, start, end)
            payload_len += byte_count

    next_offset = 0
    output_header: dict[str, Any] = {}
    if "__metadata__" in header:
        output_header["__metadata__"] = header["__metadata__"]
    for name, (item, start, end) in retained.items():
        next_item = dict(item)
        next_item["data_offsets"] = [next_offset, next_offset + (end - start)]
        output_header[name] = next_item
        next_offset += end - start
    encoded = json.dumps(output_header, ensure_ascii=False, separators=(",", ":")).encode()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for _, (_, start, end) in retained.items():
            copy_range(src, out, data_start + start, data_start + end)
    # Verify every preserved expert tensor after the rewrite.
    new_header, new_start, _ = load_header(dst)
    for name, expected in expert_hashes.items():
        item = new_header[name]
        start, end = item["data_offsets"]
        actual = tensor_sha256(dst, new_start + start, new_start + end)
        if actual != expected:
            raise SafetensorsError(f"expert tensor changed during rewrite: {name}")
    return {"source": str(src), "output": str(dst), "dropped": dropped,
            "preserved_expert_sha256": expert_hashes,
            "input_tensor_count": len(retained) + len(dropped),
            "output_tensor_count": len(retained), "output_payload_bytes": payload_len}


def update_metadata_files(source: Path, destination: Path,
                          retained_tensor_bytes: dict[str, int]) -> None:
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix == ".safetensors":
            continue
        out_path = destination / path.relative_to(source)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if path.name.endswith(".safetensors.index.json"):
            index = json.loads(path.read_text())
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict):
                raise SafetensorsError(f"invalid index weight_map: {path}")
            for key in list(weight_map):
                if canonical_name(key) in SKIP_NAMES:
                    del weight_map[key]
            metadata = index.setdefault("metadata", {})
            if "total_size" in metadata:
                metadata["total_size"] = sum(retained_tensor_bytes.values())
            out_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        elif path.name == "config.json":
            config = json.loads(path.read_text())
            config["_name_or_path"] = MODEL_NAME
            config["name_or_path"] = MODEL_NAME

            def scrub_old_source(value):
                if isinstance(value, dict):
                    return {key: scrub_old_source(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [scrub_old_source(item) for item in value]
                if isinstance(value, str) and "albucino" in value.lower():
                    return MODEL_NAME
                return value

            config = scrub_old_source(config)
            out_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        elif path.name.lower() == "readme.md":
            # Replace upstream README text with a concise derivative model note.
            continue
        else:
            shutil.copy2(path, out_path)


def build(source: Path, destination: Path) -> dict[str, Any]:
    source = source.resolve()
    destination = destination.resolve()
    if not source.is_dir():
        raise ValueError(f"source is not a directory: {source}")
    if source == destination or source in destination.parents:
        raise ValueError("destination must be outside the source directory")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"destination exists and is not empty: {destination}")

    weight_files = sorted(source.rglob("*.safetensors"))
    if not weight_files:
        raise ValueError(f"no top-level safetensors files in {source}")
    indexes = sorted(source.rglob("*.safetensors.index.json"))
    if not indexes:
        raise ValueError("source must include a safetensors index JSON")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-",
                                     dir=destination.parent))
    try:
        file_results = []
        retained_tensor_bytes: dict[str, int] = {}
        for src in weight_files:
            dst = temp_dir / src.relative_to(source)
            result = transform_safetensors(src, dst)
            file_results.append(result)
            hdr, _, _ = load_header(dst)
            for name, item in hdr.items():
                if name != "__metadata__":
                    start, end = item["data_offsets"]
                    retained_tensor_bytes[name] = end - start
        update_metadata_files(source, temp_dir, retained_tensor_bytes)
        dropped_names = sorted({n for result in file_results for n in result["dropped"]})
        if {canonical_name(n) for n in dropped_names} != SKIP_NAMES:
            raise SafetensorsError(
                f"expected to drop both shared dense tensors, found {dropped_names}"
            )
        readme = (
            f"# {MODEL_NAME}\n\n"
            "This is an INT4 MTP draft checkpoint. It omits the input embedding and "
            "output head because the serving runtime shares those tensors from the target model.\n\n"
            f"Source model: [{SOURCE_MODEL}]"
            f"(https://huggingface.co/{SOURCE_MODEL}/tree/{SOURCE_REVISION})\n\n"
            "License: Qwen Community License 1.0 (`qwen-community-1.0`). "
            "Retain the source model's license and notices when you use or redistribute this file.\n"
        )
        (temp_dir / "README.md").write_text(readme)
        receipt = {
            "format": "sglang_stripped_shared_dense_draft_v1",
            "model_name": MODEL_NAME,
            "source_model": SOURCE_MODEL,
            "source_revision": SOURCE_REVISION,
            "dropped_tensor_names": dropped_names,
            "files": file_results,
        }
        (temp_dir / "sglang_strip_receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        )
        if not (temp_dir / "config.json").is_file():
            raise SafetensorsError("source must include a root config.json")
        if destination.exists():
            destination.rmdir()
        os.replace(temp_dir, destination)
        return receipt
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="original model directory; it is read only")
    parser.add_argument("--destination", type=Path, required=True,
                        help="new output directory; it must be empty or absent")
    args = parser.parse_args()
    result = build(args.source, args.destination)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
