"""Optional native FP8 conversion for QSA DCP kernels."""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _native_e4m3_bits_to_bf16(raw):
    # FP8 values are exact in FP16 and BF16. Use Ada's native packed convert.
    half_bits = tl.inline_asm_elementwise(
        "{ .reg .b32 tmp; cvt.rn.f16x2.e4m3x2 tmp, $1; cvt.u16.u32 $0, tmp; }",
        constraints="=h,h", args=[raw.to(tl.uint16)], dtype=tl.uint16,
        is_pure=True, pack=1)
    value = half_bits.to(tl.float16, bitcast=True).to(tl.bfloat16)
    bits = value.to(tl.uint16, bitcast=True)
    # Match the existing helper's signed canonical NaNs as well.
    bits = tl.where((raw.to(tl.uint16) & 127) == 127,
                    ((raw.to(tl.uint16) & 128) << 8) | 0x7fc0, bits)
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)


_ENV = "SGLANG_QSA_NATIVE_FP8_CONVERSION"
_lock = threading.Lock()
_mode: bool | None = None
_feature_started = False
_counter_reporter_started = False
_counters: dict[str, torch.Tensor] = {}
_last_reported: dict[str, int] = {}


def _device_key(device: Any) -> str:
    return str(torch.device(device))


def _report_counters() -> None:
    while True:
        time.sleep(60)
        with _lock:
            counters = list(_counters.items())
        for key, counter in counters:
            try:
                total = int(counter.item())
                previous = _last_reported.get(key, 0)
                _last_reported[key] = total
                print(
                    "SGLANG_FEATURE_COUNT qsa_native_fp8_conversion "
                    + json.dumps({"calls_last_minute": total - previous,
                                  "device": key}, sort_keys=True,
                                  separators=(",", ":")),
                    flush=True,
                )
            except Exception as exc:
                print("WARN qsa_native_fp8_conversion counter " + str(exc), flush=True)


def native_fp8_mode(device: Any) -> bool:
    """Return the process-level native path choice and report it once."""
    global _mode, _feature_started, _counter_reporter_started
    with _lock:
        if _mode is None:
            requested = os.environ.get(_ENV) == "1"
            supported = False
            capability = None
            if requested and torch.device(device).type == "cuda":
                try:
                    capability = torch.cuda.get_device_capability(device)
                    # The exact conversion was validated on Ada SM89. Other
                    # architectures keep the reference conversion until they
                    # have their own instruction evidence.
                    supported = tuple(capability) == (8, 9)
                except Exception as exc:
                    print("WARN qsa_native_fp8_conversion capability " + str(exc), flush=True)
            _mode = bool(requested and supported)
            if not _feature_started:
                print(
                    "SGLANG_FEATURE qsa_native_fp8_conversion "
                    + json.dumps({"enabled": _mode, "requested": requested,
                                  "device_capability": capability},
                                 sort_keys=True, separators=(",", ":")),
                    flush=True,
                )
                _feature_started = True
            if requested and not supported:
                print("WARN qsa_native_fp8_conversion unsupported device; using reference conversion", flush=True)
        if _mode and not _counter_reporter_started:
            threading.Thread(target=_report_counters, daemon=True).start()
            _counter_reporter_started = True
        return bool(_mode)


def native_fp8_usage_counter(device: Any) -> torch.Tensor:
    """Return a persistent counter that the captured kernel can increment."""
    key = _device_key(device)
    with _lock:
        counter = _counters.get(key)
        if counter is None:
            counter = torch.zeros((1,), dtype=torch.int64, device=device)
            _counters[key] = counter
        return counter
