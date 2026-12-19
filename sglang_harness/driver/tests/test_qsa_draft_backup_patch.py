"""Exercise the frozen controller backup path and QSA host round trip."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import types

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
# Copied from the frozen runtime's
# sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py:_l2_transfers.
CONTROLLER_METHOD = """from __future__ import annotations
def _l2_transfers(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        pool_transfers: Optional[list[PoolTransfer]] = None,
    ) -> list[L2Transfer]:
        anchor = self.mem_pool_host.anchor_entry
        transfers = []
        if host_indices.numel() > 0:
            transfers.append(
                L2Transfer(
                    host_pool=anchor.host_pool,
                    device_pool=anchor.device_pool,
                    host_indices=host_indices,
                    device_indices=device_indices,
                    layer_mapper=anchor.layer_mapper,
                )
            )
        for pool_transfer in pool_transfers or []:
            if (
                pool_transfer.host_indices is None
                or pool_transfer.device_indices is None
            ):
                raise ValueError(f"Unresolved L2 transfer for {pool_transfer.name}.")
            entry = self.mem_pool_host.entry_map[pool_transfer.name]
            transfers.append(
                L2Transfer(
                    host_pool=entry.host_pool,
                    device_pool=entry.device_pool,
                    host_indices=pool_transfer.host_indices,
                    device_indices=pool_transfer.device_indices,
                    layer_mapper=entry.layer_mapper,
                )
            )
        return transfers
"""

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

installer = load('qsa_draft_backup_installer', ROOT / 'driver/vendor/apply_qsa_draft_backup_patch.py')
existing = load('compressed_pool_cpu_fixture', ROOT / 'pair_split/tests/test_compressed_pool.py')


def controller_backup():
    ns = {'L2Transfer': lambda **kwargs: types.SimpleNamespace(**kwargs)}
    exec(compile(CONTROLLER_METHOD, '<frozen-controller>', 'exec'), ns)
    return ns['_l2_transfers']


@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('enabled', [False, True])
def test_controller_backup_and_reload_preserves_both_segments(tmp_path, monkeypatch, rank, enabled):
    host_source = (ROOT / 'pair_split/patch/files' / installer.QSA).read_text()
    target_path = tmp_path / installer.QSA
    target_path.parent.mkdir(parents=True)
    target_path.write_text(host_source)
    installer.install(tmp_path)
    patched = target_path.read_text()
    installer.install(tmp_path)
    assert target_path.read_text() == patched
    monkeypatch.setattr(existing, 'HOST', target_path)
    counters = []
    helper = types.ModuleType('sglang.srt.mem_cache.qsa_draft_backup_feature')
    helper.count_backup = lambda n: counters.append(n)
    for name in ('sglang', 'sglang.srt', 'sglang.srt.mem_cache'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, 'sglang.srt.mem_cache.qsa_draft_backup_feature', helper)
    monkeypatch.setenv('SGLANG_QSA_DRAFT_HOST_BACKUP', '1' if enabled else '0')
    Host = existing._host_class({'os': os})
    target_data = torch.arange(64, dtype=torch.uint8).reshape(32, 1, 2) + 1
    draft_data = torch.arange(128, dtype=torch.uint8).reshape(64, 1, 2) + 11
    target = types.SimpleNamespace(device='cpu', index_state_dtype=torch.uint8,
        qsa_compressed_k_buffer_pool=[target_data], qsa_compress_ratio=4,
        qsa_index_kv_heads=1, qsa_index_head_dim=2, qsa_dcp_size=2,
        qsa_dcp_rank=rank, qsa_compressed_page_size=8, qsa_compressed_logical_page_size=16)
    draft = types.SimpleNamespace(device='cpu', index_state_dtype=torch.uint8,
        qsa_compressed_k_buffer_pool=[draft_data], qsa_compress_ratio=4,
        qsa_index_kv_heads=1, qsa_index_head_dim=2, qsa_dcp_size=1,
        qsa_compressed_page_size=16, qsa_compressed_logical_page_size=16)
    anchor = types.SimpleNamespace(logical_page_size=64, logical_size=256, page_num=4)
    host = Host(target, anchor, 'page_first_direct', draft_device_pools=(draft,),
                pin_memory=False, device='cpu', allocator_type='default')
    indices = torch.arange(64, 128)
    target_before, draft_before = target_data.clone(), draft_data.clone()
    dummy_anchor = types.SimpleNamespace(host_pool=object(), device_pool=object(), layer_mapper=None)
    entry = types.SimpleNamespace(host_pool=host, device_pool=target, layer_mapper=lambda i: i,
                                  packed_draft_device_pools=(draft,))
    core = types.SimpleNamespace(mem_pool_host=types.SimpleNamespace(anchor_entry=dummy_anchor,
                                entry_map={'qsa': entry}))
    transfer = types.SimpleNamespace(name='qsa', host_indices=indices, device_indices=indices)
    # Zero primary indices keep only the real QSA sidecar. This is the same
    # controller method used by start_writing; it creates no draft transfer.
    transfers = controller_backup()(core, torch.empty(0), torch.empty(0), [transfer])
    assert len(transfers) == 1 and transfers[0].device_pool is target
    for item in transfers:
        item.host_pool.backup_from_device_all_layer(item.device_pool, item.host_indices,
                                                   item.device_indices, 'direct')
    assert torch.equal(host._split_host_target_view()[1, 0], target_before[8:16])
    if enabled:
        assert counters == [1]
        assert torch.equal(host._split_host_draft_view()[1, 0], draft_before[16:32])
    else:
        assert counters == []
        assert not torch.any(host._split_host_draft_view()[1, 0])
    target_data.zero_()
    draft_data.zero_()
    host.load_to_device_per_layer(target, indices, indices, 0, 'direct')
    host.load_to_device_per_layer(draft, indices, indices, 1, 'direct', is_draft=True)
    assert torch.equal(target_data[8:16], target_before[8:16])
    if enabled:
        assert torch.equal(draft_data[16:32], draft_before[16:32])
    else:
        assert not torch.equal(draft_data[16:32], draft_before[16:32])


def test_feature_marker_and_plan_counters(monkeypatch, capsys):
    from unittest import mock
    ns = {}
    exec(installer.FEATURE, ns)
    with mock.patch('threading.Thread') as thread:
        ns['start']()
        ns['count_backup'](2)
        assert ns['_counts'] == {'target_backup_plans': 1, 'draft_backup_plans': 2}
        thread.assert_called_once()
    assert 'SGLANG_FEATURE qsa_draft_host_backup {"enabled": true}' in capsys.readouterr().out


def test_multiple_draft_pools_warn_without_overwriting(monkeypatch, capfd):
    source = (ROOT / 'pair_split/patch/files' / installer.QSA).read_text()
    tree = ast.parse(installer.patch_source(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == 'QSACompressedPoolHost')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'backup_from_device_all_layer')
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {'os': os}
    exec(compile(module, '<patched-qsa>', 'exec'), ns)
    helper = types.ModuleType('sglang.srt.mem_cache.qsa_draft_backup_feature')
    counts = []
    helper.count_backup = lambda n: counts.append(n)
    for name in ('sglang', 'sglang.srt', 'sglang.srt.mem_cache'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, 'sglang.srt.mem_cache.qsa_draft_backup_feature', helper)
    monkeypatch.setenv('SGLANG_QSA_DRAFT_HOST_BACKUP', '1')
    target, draft1, draft2 = object(), object(), object()
    calls = []
    pool = types.SimpleNamespace(qsa_dcp_size=2, device_pool=target,
            mtp_draft_device_pools=(draft1, draft2),
            _split_backup_from_device=lambda *args: calls.append(args[0]))
    ns['backup_from_device_all_layer'](pool, target, None, None, 'direct')
    assert calls == [target] and counts == [0]
    assert 'WARN qsa_draft_backup multiple draft pools unsupported' in capfd.readouterr().out
