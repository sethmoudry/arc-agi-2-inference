#!/usr/bin/env python3
"""Install an opt-in exact native E4M3 conversion in QSA DCP attention."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import shutil


MARKER = "SGLANG_QSA_NATIVE_FP8_CONVERSION_PATCH"
KERNELS = Path("sglang/srt/layers/attention/qsa/dcp_kernels.py")
HELPER = Path("sglang/srt/layers/attention/qsa/native_fp8_conversion.py")


def replace_once(source: str, anchor: str, replacement: str, label: str) -> str:
    count = source.count(anchor)
    if count != 1:
        raise ValueError(f"{label}: expected one patch anchor, found {count}")
    return source.replace(anchor, replacement, 1)


def patch_source(source: str) -> str:
    if MARKER in source:
        return source
    import_anchor = '''from sglang.srt.layers.attention.qsa.sparse_attn import (
    _e4m3_bits_to_bf16,
    _fa2_prefix_sum,
)
'''
    import_insert = import_anchor + '''from sglang.srt.layers.attention.qsa.native_fp8_conversion import (
    _native_e4m3_bits_to_bf16,
    native_fp8_mode,
    native_fp8_usage_counter,
)
# SGLANG_QSA_NATIVE_FP8_CONVERSION_PATCH
'''
    result = replace_once(source, import_anchor, import_insert, "QSA imports")

    kernel_anchor = '''    q, k, v, slots, output, lse,
    SCALE: tl.constexpr, TOPK: tl.constexpr,
'''
    kernel_insert = '''    q, k, v, slots, output, lse, usage_counter,
    SCALE: tl.constexpr, TOPK: tl.constexpr,
    NATIVE_FP8: tl.constexpr,
'''
    result = replace_once(result, kernel_anchor, kernel_insert, "kernel arguments")

    row_anchor = '''    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
'''
    row_insert = row_anchor + '''    if NATIVE_FP8 and row == 0 and kv_head == 0:
        tl.atomic_add(usage_counter, 1, sem="relaxed")
'''
    result = replace_once(result, row_anchor, row_insert, "graph replay counter")

    conversion_anchor = '''        if FP8_E4M3:
            keys = _e4m3_bits_to_bf16(keys)
            values = _e4m3_bits_to_bf16(values)
'''
    conversion_insert = '''        if FP8_E4M3:
            if NATIVE_FP8:
                keys = _native_e4m3_bits_to_bf16(keys)
                values = _native_e4m3_bits_to_bf16(values)
            else:
                keys = _e4m3_bits_to_bf16(keys)
                values = _e4m3_bits_to_bf16(values)
'''
    result = replace_once(result, conversion_anchor, conversion_insert, "FP8 conversion")

    launch_anchor = '''    _dcp_sparse_attention[(rows, k.shape[1])](
        q, k, v, slots, output, lse,
'''
    launch_insert = '''    native_fp8 = bool(fp8 and native_fp8_mode(q.device))
    usage_counter = native_fp8_usage_counter(q.device)
    _dcp_sparse_attention[(rows, k.shape[1])](
        q, k, v, slots, output, lse, usage_counter,
'''
    result = replace_once(result, launch_anchor, launch_insert, "kernel launch")

    constexpr_anchor = '''        HEAD_DIM=dim, BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=16, FP8_E4M3=fp8, num_warps=4, num_stages=2,
'''
    constexpr_insert = '''        HEAD_DIM=dim, BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=16, FP8_E4M3=fp8, NATIVE_FP8=native_fp8,
        num_warps=4, num_stages=2,
'''
    result = replace_once(result, constexpr_anchor, constexpr_insert, "kernel constexpr")
    ast.parse(result)
    return result


def install(runtime_root: Path, helper_source: Path) -> tuple[Path, Path]:
    """Accept site-packages or its parent; add helper and patch frozen source."""
    runtime_root = Path(runtime_root)
    direct = runtime_root / "sglang/srt"
    nested = runtime_root / "site-packages/sglang/srt"
    runtime_srt = direct if direct.is_dir() else nested if nested.is_dir() else None
    if runtime_srt is None:
        raise FileNotFoundError(
            f"no SGLang source found under {runtime_root} or {runtime_root / 'site-packages'}"
        )
    kernel_path = runtime_srt / "layers/attention/qsa/dcp_kernels.py"
    helper_path = runtime_srt / "layers/attention/qsa/native_fp8_conversion.py"
    before = kernel_path.read_text()
    after = patch_source(before)
    helper_path.parent.mkdir(parents=True, exist_ok=True)
    if helper_path.resolve() != Path(helper_source).resolve():
        shutil.copyfile(helper_source, helper_path)
    if after != before:
        kernel_path.write_text(after)
    return kernel_path, helper_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument(
        "--helper-source",
        type=Path,
        default=Path(__file__).resolve().parent / "qsa_native_fp8_conversion.py",
    )
    args = parser.parse_args()
    kernel_path, helper_path = install(args.runtime_root, args.helper_source)
    print(f"SGLANG_QSA_NATIVE_FP8_CONVERSION path={kernel_path}")
    print(f"SGLANG_QSA_NATIVE_FP8_CONVERSION helper={helper_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
