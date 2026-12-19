"""CPU checks for the opt-in QSA Ada SM89 native FP8 E4M3 PTX conversion."""

from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
import sys
import types
from unittest import mock

import pytest
import torch


DRIVER = Path(__file__).resolve().parents[1]
HARNESS = DRIVER.parent
VENDOR = DRIVER / "vendor"
PAIR_SPLIT_KERNEL = (
    HARNESS
    / "pair_split"
    / "patch"
    / "files"
    / "sglang"
    / "srt"
    / "layers"
    / "attention"
    / "qsa"
    / "dcp_kernels.py"
)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_helper_on_cpu(name: str):
    """Load qsa_native_fp8_conversion.py on CPU hosts without a Triton wheel."""
    fake_triton = types.ModuleType("triton")
    fake_triton.jit = lambda fn: fn
    fake_tl = types.ModuleType("triton.language")
    fake_triton.language = fake_tl
    with mock.patch.dict(
        sys.modules,
        {"triton": fake_triton, "triton.language": fake_tl},
    ):
        return _load(VENDOR / "qsa_native_fp8_conversion.py", name)


def test_patch_source_injects_native_fp8_and_is_idempotent():
    patcher = _load(VENDOR / "apply_qsa_native_fp8_conversion.py", "qsa_native_patcher")
    baseline = PAIR_SPLIT_KERNEL.read_text()

    patched = patcher.patch_source(baseline)
    ast.parse(patched)

    assert patched != baseline
    assert patcher.patch_source(patched) == patched
    assert patched.count("SGLANG_QSA_NATIVE_FP8_CONVERSION_PATCH") == 1
    assert "_native_e4m3_bits_to_bf16" in patched
    assert "NATIVE_FP8=native_fp8" in patched
    assert 'tl.atomic_add(usage_counter, 1, sem="relaxed")' in patched
    # Reference path must remain intact when NATIVE_FP8 is False.
    assert "keys = _e4m3_bits_to_bf16(keys)" in patched
    assert "values = _e4m3_bits_to_bf16(values)" in patched


def test_installer_accepts_site_directory_and_parent(tmp_path):
    patcher = _load(VENDOR / "apply_qsa_native_fp8_conversion.py", "qsa_native_paths")
    helper = VENDOR / "qsa_native_fp8_conversion.py"
    source_name = "sglang/srt/layers/attention/qsa/dcp_kernels.py"
    baseline = PAIR_SPLIT_KERNEL.read_text()
    site = tmp_path / "site-packages"
    kernel = site / source_name
    kernel.parent.mkdir(parents=True)
    kernel.write_text(baseline)

    first, first_helper = patcher.install(site, helper)
    second, second_helper = patcher.install(tmp_path, helper)

    assert first == second == kernel
    assert first_helper == second_helper
    assert first.read_text().count("SGLANG_QSA_NATIVE_FP8_CONVERSION_PATCH") == 1
    assert first_helper.read_bytes() == helper.read_bytes()
    assert "calls_last_minute" in first_helper.read_text()
    assert "SGLANG_FEATURE qsa_native_fp8_conversion " in first_helper.read_text()


def test_helper_uses_ada_sm89_ptx_and_preserves_signed_canonical_nan():
    source = (VENDOR / "qsa_native_fp8_conversion.py").read_text()
    ast.parse(source)
    assert "cvt.rn.f16x2.e4m3x2" in source
    assert "0x7fc0" in source
    assert "tuple(capability) == (8, 9)" in source


def test_native_fp8_mode_gates_on_env_and_sm89_capability(capsys):
    # Default (flag unset): disabled even on SM89.
    mod_off = _load_helper_on_cpu("qsa_fp8_off")
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("SGLANG_QSA_NATIVE_FP8_CONVERSION", None)
        assert mod_off.native_fp8_mode(torch.device("cpu")) is False

    # Flag enabled on CPU: disabled with warning.
    mod_cpu = _load_helper_on_cpu("qsa_fp8_cpu")
    with mock.patch.dict(os.environ, {"SGLANG_QSA_NATIVE_FP8_CONVERSION": "1"}):
        assert mod_cpu.native_fp8_mode(torch.device("cpu")) is False
    out = capsys.readouterr().out
    assert "SGLANG_FEATURE qsa_native_fp8_conversion" in out
    assert "unsupported device" in out

    # Flag enabled on CUDA SM80 (Ampere): disabled.
    mod_sm80 = _load_helper_on_cpu("qsa_fp8_sm80")
    with (
        mock.patch.dict(os.environ, {"SGLANG_QSA_NATIVE_FP8_CONVERSION": "1"}),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)),
    ):
        assert mod_sm80.native_fp8_mode(torch.device("cuda:0")) is False

    # Flag enabled on CUDA SM89 (Ada Lovelace / L4): enabled.
    mod_sm89 = _load_helper_on_cpu("qsa_fp8_sm89")
    with (
        mock.patch.dict(os.environ, {"SGLANG_QSA_NATIVE_FP8_CONVERSION": "1"}),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
        mock.patch.object(mod_sm89.threading, "Thread") as thread_cls,
    ):
        assert mod_sm89.native_fp8_mode(torch.device("cuda:0")) is True
        thread_cls.return_value.start.assert_called_once()


def test_usage_counter_allocates_and_reuses_per_device_tensor():
    mod = _load_helper_on_cpu("qsa_fp8_counter")
    first = mod.native_fp8_usage_counter(torch.device("cpu"))
    second = mod.native_fp8_usage_counter("cpu")
    assert first is second
    assert first.shape == (1,)
    assert first.dtype == torch.int64
    assert int(first.item()) == 0
