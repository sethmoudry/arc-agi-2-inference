import ast
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
sys.path.insert(0, str(VENDOR))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cache_reset = load_module("sglang_cache_reset_test", VENDOR / "cache_reset.py")
installer = load_module(
    "sglang_profiled_pre_kv_installer_test",
    VENDOR / "apply_profiled_pre_kv_hooks.py")


RESET_SOURCE = (ROOT.parent / 'compact_mamba/patch/files/sglang/srt/mem_cache/unified_radix_cache.py').read_text()

PATCHED_MODULES = {}


def patched_reset(events):
    import hashlib
    assert hashlib.sha256(RESET_SOURCE.encode()).hexdigest() == installer.UNIFIED_RESET_SHA
    source = installer.compose_unified_reset_source(RESET_SOURCE)
    parsed = ast.parse(source)
    cls = next(n for n in parsed.body if isinstance(n, ast.ClassDef) and n.name == "UnifiedRadixCache")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_reset_full")
    fixture = ast.ClassDef(name="FakeCache", bases=[], keywords=[], body=[method], decorator_list=[])
    source = compile(ast.fix_missing_locations(ast.Module(body=[fixture], type_ignores=[])), "reset_fixture.py", "exec")
    package = types.ModuleType("sglang_int3")
    module = types.ModuleType("sglang_int3.cache_reset")
    module.drain_cache_before_reset = cache_reset.drain_cache_before_reset
    package.cache_reset = module
    namespace = {}
    PATCHED_MODULES.update({"sglang_int3": package,
                            "sglang_int3.cache_reset": module})
    exec(source, namespace)

    instance = namespace["FakeCache"]()
    instance.tree_core = types.SimpleNamespace(
        reset=lambda: events.append("tree_reset"),
        kv_events=types.SimpleNamespace(record_all_cleared=lambda: events.append("kv_events")))
    instance.session_refs = types.SimpleNamespace(
        reset=lambda: events.append("session_reset"))
    instance.session = types.SimpleNamespace(slots=types.SimpleNamespace(clear=lambda: events.append("slots_clear")))
    instance.buffer_pipeline = types.SimpleNamespace(reset=lambda: events.append("pipeline_reset"))
    instance.cache_controller = types.SimpleNamespace(enable_storage=False,
        reset=lambda: events.append("controller_reset"),
        mem_pool_host=types.SimpleNamespace(clear=lambda: events.append("host_pool_clear")))
    instance.enable_storage = False
    return instance


class CacheResetTests(unittest.TestCase):
    def test_flag_off_keeps_existing_reset_order(self):
        events = []
        instance = patched_reset(events)
        with patch.dict(os.environ, {"SGLANG_HICACHE_DRAIN_ON_RESET": "0"}, clear=False):
            with patch.dict(sys.modules, {**PATCHED_MODULES, "torch": None}):
                instance._reset_full()
        self.assertEqual(events, ["tree_reset", "session_reset", "slots_clear", "pipeline_reset", "controller_reset", "host_pool_clear", "kv_events"])

    def test_enabled_reset_fences_before_tree_reset(self):
        events = []
        instance = patched_reset(events)
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            synchronize=lambda: events.append("device_sync")))
        with patch.dict(os.environ, {"SGLANG_HICACHE_DRAIN_ON_RESET": "1"}, clear=False):
            with patch.dict(sys.modules, {**PATCHED_MODULES, "torch": torch}):
                instance._reset_full()
        self.assertEqual(events, ["device_sync", "tree_reset", "session_reset", "slots_clear", "pipeline_reset", "controller_reset", "host_pool_clear", "kv_events"])

    def test_fence_failure_prevents_all_reset_mutations(self):
        events = []
        instance = patched_reset(events)

        def fail_sync():
            events.append("device_sync")
            raise RuntimeError("sync failed")

        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=fail_sync))
        with patch.dict(os.environ, {"SGLANG_HICACHE_DRAIN_ON_RESET": "1"}, clear=False):
            with patch.dict(sys.modules, {**PATCHED_MODULES, "torch": torch}):
                with self.assertRaisesRegex(RuntimeError, "sync failed"):
                    instance._reset_full()
        self.assertEqual(events, ["device_sync"])

    def test_storage_backend_fails_before_sync_or_reset(self):
        events = []
        instance = patched_reset(events)
        instance.cache_controller.enable_storage = True
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            synchronize=lambda: events.append("device_sync")))
        with patch.dict(os.environ, {"SGLANG_HICACHE_DRAIN_ON_RESET": "1"}, clear=False):
            with patch.dict(sys.modules, {**PATCHED_MODULES, "torch": torch}):
                with self.assertRaisesRegex(RuntimeError, "in-memory HiCache only"):
                    instance._reset_full()
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
