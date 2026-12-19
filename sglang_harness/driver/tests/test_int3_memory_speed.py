import importlib.util
import os
from pathlib import Path
import tarfile
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1] / 'vendor'
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ws = load('workspace', ROOT / 'int3_source/workspace.py')
installer = load('cadence_installer', ROOT / 'apply_int3_memory_speed_patch.py')

def test_alias_and_stable_views():
    scheme = SimpleNamespace(_hidden_size=8, _intermediate_size=4, _local_experts=2, _params_dtype=torch.float16)
    layer = SimpleNamespace(_sglang_int3_scheme=scheme, w13_weight_packed=torch.empty(1))
    model = SimpleNamespace(modules=lambda: [layer], top_k=2)
    # A minimal replacement for the runtime tuning module.
    import sys, types
    package = types.ModuleType('sglang_int3')
    package.__path__ = []
    sys.modules['sglang_int3'] = package
    mod = types.ModuleType('sglang_int3.int3_kernels')
    mod.padded_route_capacity = lambda routes, experts, block: ((routes + experts * block + block - 1) // block) * block
    mod.resolve_tuning = lambda *a, **k: {'split_k': 1}
    sys.modules[mod.__name__] = mod
    ws.__package__ = 'sglang_int3'
    with patch.dict(os.environ, {'SGLANG_INT3_PERSISTENT_WORKSPACE':'1', 'SGLANG_INT3_ALIAS_PARTIALS':'1', 'SGLANG_INT3_PREFILL_CHUNK_512':'1', 'SGLANG_INT3_BACKEND':'native'}):
        receipt = ws.reserve_persistent_workspace(model, max_chunk=2048, max_running=32)
        state = ws.persistent_workspace_for_device(torch.device('cpu'))
        a, b = state['native_partial13'], state['native_partial2']
        assert a.data_ptr() == b.data_ptr()
        assert receipt['max_chunk'] == 512
        a.fill_(3)
        assert torch.equal(a, torch.full_like(a, 3))
        b.fill_(7)
        assert torch.equal(b, torch.full_like(b, 7))
        assert state['native_partial13'].data_ptr() == a.data_ptr()
        assert receipt['allocated_bytes'] == sum(t.untyped_storage().nbytes() for t in {t.untyped_storage().data_ptr():t for t in state.values()}.values())

def test_chunk_keeps_rows_and_routes():
    x = torch.arange(1027 * 3).view(1027, 3).float()
    ids = torch.arange(1027 * 2).view(1027, 2)
    weights = (ids + 1).float()
    calls = []
    def native(x, w13, w2, s13, s2, weights, ids, **kw):
        calls.append(len(x))
        return x + ids[:, :1] + weights[:, :1]
    with patch.dict(os.environ, {'SGLANG_INT3_PREFILL_CHUNK_512':'1'}):
        actual = ws.chunked_native_moe(native, x, None, None, None, None, weights, ids, inplace=False)
    assert calls == [512, 512, 3]
    assert torch.equal(actual, x + ids[:, :1] + weights[:, :1])

def test_frozen_scheduler_consumes_interval():
    archive_env = os.environ.get('SGLANG_PHASE2_ARCHIVE')
    archive = Path(archive_env) if archive_env else None
    if archive is None or not archive.is_file():
        import pytest
        pytest.skip('Set SGLANG_PHASE2_ARCHIVE to run frozen scheduler check')
    with tarfile.open(archive) as f:
        source = f.extractfile('sglang/srt/managers/scheduler.py').read().decode()
    assert 'elif self._should_defer_prefill():' in source
    assert 'self._arm_prefill_decode_interval(ret)' in source
    patched = installer.patch_text(source)
    assert installer.patch_text(patched) == patched
    tree = __import__('ast').parse(patched)
    cls = next(n for n in tree.body if isinstance(n, __import__('ast').ClassDef) and n.name == 'Scheduler')
    methods = [n for n in cls.body if isinstance(n, __import__('ast').FunctionDef) and n.name in ('_should_defer_prefill', '_arm_prefill_decode_interval')]
    import ast, sys, types
    # Use an in-memory fake telemetry module and execute the actual scheduler methods.
    mod = types.ModuleType('sglang_int3.workspace'); mod.feature_count = lambda *a: None
    with patch.dict(sys.modules, {'sglang_int3.workspace': mod}):
        namespace = {'Optional': __import__('typing').Optional, 'ScheduleBatch': object}
        exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), '<scheduler>', 'exec'), namespace)
        owner = SimpleNamespace(prefill_decode_interval=2, _prefill_decode_interval_remaining=0, require_mlp_sync=False)
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True))
        namespace['_arm_prefill_decode_interval'](owner, batch)
        assert [namespace['_should_defer_prefill'](owner) for _ in range(3)] == [True, True, False]
