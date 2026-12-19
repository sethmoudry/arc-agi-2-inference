"""CPU tests for the guarded compact Mamba capacity path."""

from __future__ import annotations

import ast
import dataclasses
import logging
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

try:
    from .source_helpers import DEPENDENCIES, ROOT, SRT
except ImportError:  # unittest discover imports test modules without a package.
    from source_helpers import DEPENDENCIES, ROOT, SRT


PATCH = SRT / "mem_cache"


def _extract_module_functions(path: Path, names: set[str], namespace: dict):
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    found = {node.name for node in nodes}
    if found != names:
        raise AssertionError(f"Missing functions in {path}: {sorted(names - found)}")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


def _extract_method(path: Path, class_name: str, method_names: set[str], namespace: dict):
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    nodes = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in method_names]
    found = {node.name for node in nodes}
    if found != method_names:
        raise AssertionError(f"Missing {class_name} methods: {sorted(method_names - found)}")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


class _Flag:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def _capacity_namespace(compact: bool, *, skip_decode_lock=False):
    cache_settings = types.SimpleNamespace(disable_radix_cache=False)
    schedule = types.SimpleNamespace(
        disable_overlap_schedule=False,
        max_running_requests=64,
        max_mamba_cache_size=64,
    )
    helper = types.ModuleType("sglang.srt.mem_cache.mamba_compact")
    helper.compact_mamba_enabled = lambda: compact
    ns = {
        "get_memory": lambda: cache_settings,
        "get_schedule": lambda: schedule,
        "envs": types.SimpleNamespace(
            SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=_Flag(skip_decode_lock)
        ),
        "mamba_extra_buffer_enabled": lambda: True,
        "mamba_extra_buffer_lazy_enabled": lambda: True,
        "MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO": 3,
        "MAMBA_CACHE_BASE_RATIO_DROP_ON_SKIP": 1,
        "MAMBA_CACHE_V2_ADDITIONAL_RATIO_OVERLAP": 2,
        "MAMBA_CACHE_V2_ADDITIONAL_RATIO_OVERLAP_LAZY": 1,
        "MAMBA_CACHE_V2_ADDITIONAL_RATIO_NO_OVERLAP": 1,
        "MAMBA_CACHE_V2_ADDITIONAL_RATIO_NO_BUFFER": 1,
        "logger": logging.getLogger("test.mamba.capacity"),
        "get_parallel": lambda: types.SimpleNamespace(config=types.SimpleNamespace(pp_size=1)),
    }
    _extract_method(
        PATCH / "kv_cache_configurator.py",
        "KVCacheConfigurator",
        {"_calculate_mamba_ratio", "resolve_max_num_reqs"},
        ns,
    )
    return ns, helper, schedule


class _FakeAllocator:
    def __init__(self, available, events):
        self.available = available
        self.events = events

    def schedulable_available_size(self):
        return self.available


class _FakeTree:
    def __init__(self, allocator, events, *, refill=0, cache_controller=None):
        self.allocator = allocator
        self.events = events
        self.refill = refill
        self.cache_controller = cache_controller

    def supports_mamba(self):
        return True

    def writing_check(self, *, write_back=False):
        self.events.append(("writeback", write_back))
        self.allocator.available += self.refill

    def evict_for_alloc(self, params):
        self.events.append(("evict", params.mamba_num))


class _FakeHybridPool:
    def __init__(self, allocator, events):
        self.mamba_allocator = allocator
        self.enable_mamba_extra_buffer_lazy = True
        self.events = events

    def alloc(self, reqs):
        self.events.append(("pool_alloc", len(reqs)))
        return [0] * len(reqs)


class MambaCapacityTests(unittest.TestCase):
    def test_ratio_and_admission_are_two_only_under_compact_guard(self):
        for compact, expected_ratio, expected_req_cap in (
            (False, 4, 16),
            (True, 2, 32),
        ):
            ns, helper, schedule = _capacity_namespace(compact)
            # Bind methods to a real small object so resolve can call the ratio.
            cfg = type("Cfg", (), {})()
            cfg.model_config = types.SimpleNamespace(context_len=128)
            cfg.ps = types.SimpleNamespace(attn_dp_size=1)
            cfg.mambaish_config = object()
            cfg._calculate_mamba_ratio = types.MethodType(ns["_calculate_mamba_ratio"], cfg)
            cfg.resolve_max_num_reqs = types.MethodType(ns["resolve_max_num_reqs"], cfg)
            with patch.dict(sys.modules, {"sglang.srt.mem_cache.mamba_compact": helper}):
                self.assertEqual(cfg._calculate_mamba_ratio(), expected_ratio)
                self.assertEqual(cfg.resolve_max_num_reqs(token_capacity=256), expected_req_cap)
            # Compact mode changes the request divisor, not the number or size
            # of physical Mamba rows reserved by the pool.
            self.assertEqual(schedule.max_mamba_cache_size, 64)

    def test_skip_decode_lock_off_path_keeps_legacy_ratio(self):
        ns, helper, _ = _capacity_namespace(False, skip_decode_lock=True)
        cfg = type("Cfg", (), {})()
        cfg._calculate_mamba_ratio = types.MethodType(ns["_calculate_mamba_ratio"], cfg)
        with patch.dict(sys.modules, {"sglang.srt.mem_cache.mamba_compact": helper}):
            self.assertEqual(cfg._calculate_mamba_ratio(), 3)

    def test_mamba_pool_bytes_stay_fixed_when_only_admission_ratio_changes(self):
        # Execute the exact state byte counter used by MambaPool. Its result is
        # a function of allocated tensors, not the request admission divisor.
        pool_source = DEPENDENCIES / "mem_cache/memory_pool.py"
        tree = ast.parse(pool_source.read_text())
        pool_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MambaPool")
        state_cls = next(node for node in pool_cls.body if isinstance(node, ast.ClassDef) and node.name == "State")
        method = next(node for node in state_cls.body if isinstance(node, ast.FunctionDef) and node.name == "mem_usage_bytes")
        helper_ns = {"dataclasses": dataclasses, "get_tensor_size_bytes": lambda x: 0 if x is None else sum(t.numel() * t.element_size() for t in x) if isinstance(x, list) else x.numel() * x.element_size()}
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[])), str(pool_source), "exec"), helper_ns)

        @dataclasses.dataclass
        class StateBytes:
            conv: list
            temporal: torch.Tensor

        StateBytes.mem_usage_bytes = helper_ns["mem_usage_bytes"]
        def pool_bytes(slots_with_padding):
            state = StateBytes(
                conv=[torch.zeros((slots_with_padding, 16), dtype=torch.bfloat16)],
                temporal=torch.zeros((slots_with_padding, 32), dtype=torch.bfloat16),
            )
            return state.mem_usage_bytes()

        slots_64 = pool_bytes(65)   # 64 usable rows plus the reserved row.
        slots_128 = pool_bytes(129) # 128 usable rows plus the reserved row.
        bytes_per_slot = (16 + 32) * 2
        self.assertEqual(slots_64, 65 * bytes_per_slot)
        self.assertEqual(slots_128, 129 * bytes_per_slot)
        # The padding row makes 64 usable slots almost, but not exactly, half
        # the bytes of 128 usable slots.
        self.assertEqual(slots_128, 2 * slots_64 - bytes_per_slot)

    def test_pressure_drain_then_evict_uses_recomputed_shortfall(self):
        helper_ns = _extract_module_functions(
            PATCH / "mamba_compact.py",
            {"compact_mamba_enabled", "reclaim_compact_mamba"},
            {"os": __import__("os")},
        )
        events = []
        allocator = _FakeAllocator(available=0, events=events)
        tree = _FakeTree(allocator, events, refill=1, cache_controller=object())
        compact_module = types.ModuleType("sglang.srt.mem_cache.mamba_compact")
        compact_module.compact_mamba_enabled = lambda: True
        compact_module.reclaim_compact_mamba = helper_ns["reclaim_compact_mamba"]
        hybrid_type = type("HybridReqToTokenPool", (), {})
        ns = {
            "torch": torch,
            "TYPE_CHECKING": False,
            "HybridReqToTokenPool": hybrid_type,
            "MAMBA_STATE_PER_REQ_NO_CACHE": 1,
            "MAMBA_STATE_PER_REQ_PREFIX_CACHE": 3,
            "MAMBA_STATE_PER_REQ_PREFIX_CACHE_LAZY": 2,
            "EvictParams": lambda **kwargs: types.SimpleNamespace(**kwargs),
        }
        _extract_module_functions(PATCH / "allocation.py", {"alloc_req_slots"}, ns)
        pool = type("FakePool", (_FakeHybridPool, hybrid_type), {})(allocator, events)
        reqs = [object()]
        with patch.dict(sys.modules, {"sglang.srt.mem_cache.mamba_compact": compact_module}):
            ns["alloc_req_slots"](pool, reqs, tree)
        self.assertEqual(events, [("writeback", True), ("evict", 1), ("pool_alloc", 1)])

    def test_flags_off_pressure_path_keeps_legacy_evict_amount(self):
        compact_module = types.ModuleType("sglang.srt.mem_cache.mamba_compact")
        compact_module.compact_mamba_enabled = lambda: False
        compact_module.reclaim_compact_mamba = lambda *args: self.fail("off path drained HiCache")
        events = []
        allocator = _FakeAllocator(available=0, events=events)
        tree = _FakeTree(allocator, events, refill=1, cache_controller=object())
        hybrid_type = type("HybridReqToTokenPool", (), {})
        ns = {
            "torch": torch,
            "TYPE_CHECKING": False,
            "HybridReqToTokenPool": hybrid_type,
            "MAMBA_STATE_PER_REQ_NO_CACHE": 1,
            "MAMBA_STATE_PER_REQ_PREFIX_CACHE": 3,
            "MAMBA_STATE_PER_REQ_PREFIX_CACHE_LAZY": 2,
            "EvictParams": lambda **kwargs: types.SimpleNamespace(**kwargs),
        }
        _extract_module_functions(PATCH / "allocation.py", {"alloc_req_slots"}, ns)
        pool = type("FakePool", (_FakeHybridPool, hybrid_type), {})(allocator, events)
        with patch.dict(sys.modules, {"sglang.srt.mem_cache.mamba_compact": compact_module}):
            ns["alloc_req_slots"](pool, [object()], tree)
        self.assertEqual(events, [("evict", 2), ("pool_alloc", 1)])


if __name__ == "__main__":
    unittest.main()
