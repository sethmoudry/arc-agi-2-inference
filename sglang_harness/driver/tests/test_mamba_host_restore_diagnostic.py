"""CPU checks for the completed compact Mamba host-restore diagnostic."""
import importlib.util
import os
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest
import torch

VENDOR = Path(__file__).resolve().parents[1] / 'vendor'
ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = (
    Path(os.environ['SGLANG_PHASE2_ARCHIVE'])
    if os.environ.get('SGLANG_PHASE2_ARCHIVE')
    else Path('')
)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


installer = load('mamba_host_restore_installer', VENDOR / 'apply_mamba_host_restore_diagnostic.py')
compact_installer = load('mamba_diagnostics_installer', VENDOR / 'apply_compact_diagnostics_patch.py')
helper_path = VENDOR / 'mamba_host_restore_diagnostic.py'


def _transfer(host_slot, device_slot, *, is_draft=False, mismatch=False):
    host = SimpleNamespace(layout='layer_first')
    host.temporal_buffer = torch.arange(48, dtype=torch.float32).reshape(4, 3, 4).clone()
    host.conv_buffer = [torch.arange(24, dtype=torch.float32).reshape(4, 3, 2).clone()]
    host_sibling = torch.arange(36, dtype=torch.float32).reshape(4, 3, 3).clone()
    host.slot_sibling_specs = [SimpleNamespace(name='ple_context', host_buffer=host_sibling,
                                                device_layers=None)]
    layer_map = {1: 3} if is_draft else {1: 0, 4: 1, 6: 2}
    layers = 1 if is_draft else 3
    device_cache = SimpleNamespace(
        temporal=torch.empty((layers, 4, 4), dtype=torch.float32),
        conv=[torch.empty((layers, 4, 2), dtype=torch.float32)],
    )
    # Slot siblings are one packed target+draft tensor on the source pool.
    device_sibling = torch.empty((4, 4, 3), dtype=torch.float32)
    for model_layer, host_layer in layer_map.items():
        device_layer = 0 if is_draft else host_layer
        device_cache.temporal[device_layer, device_slot].copy_(host.temporal_buffer[host_layer, host_slot])
        device_cache.conv[0][device_layer, device_slot].copy_(host.conv_buffer[0][host_layer, host_slot])
    for host_layer in range(4):
        device_sibling[host_layer, device_slot].copy_(host_sibling[host_layer, host_slot])
    device_pool = SimpleNamespace(mamba_cache=device_cache)
    host.slot_sibling_specs[0].device_layers = device_sibling
    if mismatch:
        device_cache.temporal[0, device_slot, 0] += 1
    return SimpleNamespace(host_pool=host, device_pool=device_pool,
                           host_indices=torch.tensor([host_slot]),
                           device_indices=torch.tensor([device_slot]), is_draft=is_draft,
                           layer_mapper=lambda layer: layer_map.get(layer))


def test_installer_patches_frozen_transfer_and_compact_component_sources(tmp_path):
    if not ARCHIVE.is_file():
        pytest.skip('exp537 frozen runtime source archive is not available')
    with tarfile.open(ARCHIVE, 'r:gz') as archive:
        transfer_source = archive.extractfile('sglang/srt/mem_cache/l2_transfer.py').read()
        core_source = archive.extractfile(
            'sglang/srt/mem_cache/unified_cache/unified_tree_core.py').read()
    compact_root = ROOT / 'compact_mamba/patch/files'
    component_source = compact_root / 'sglang/srt/mem_cache/unified_cache/components/mamba_component.py'
    transfer = tmp_path / 'sglang/srt/mem_cache/l2_transfer.py'
    component = tmp_path / 'sglang/srt/mem_cache/unified_cache/components/mamba_component.py'
    core = tmp_path / 'sglang/srt/mem_cache/unified_cache/unified_tree_core.py'
    transfer.parent.mkdir(parents=True)
    component.parent.mkdir(parents=True)
    transfer.write_bytes(transfer_source)
    component.write_bytes(component_source.read_bytes())
    core.parent.mkdir(parents=True, exist_ok=True)
    core.write_bytes(core_source)
    for relative in (compact_installer.COMPACT, compact_installer.ARGS):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((compact_root / relative).read_bytes())
    compact_installer.install(tmp_path)

    first = installer.install(tmp_path, helper_source=helper_path)
    transfer_patched, component_patched = transfer.read_text(), component.read_text()
    installer.install(tmp_path, helper_source=helper_path)
    assert transfer.read_text() == transfer_patched
    assert component.read_text() == component_patched
    assert installer.MARK in transfer_patched and installer.MARK in component_patched
    assert installer.BOOT_MARK in transfer_patched
    assert 'start_diagnostic()' in transfer_patched
    assert transfer_patched.index('snapshot_restore_siblings()') < transfer_patched.index('for layer_id in range(layer_num)')
    assert transfer_patched.index('snapshot_restore_layer(layer_id)') < transfer_patched.index('on_layer_done(layer_id)')
    assert transfer_patched.index('ack_finish.record()') < transfer_patched.index('verify_completed_host_restore(transfers, ack_finish')
    assert 'begin_restore_snapshot(transfers, layer_num)' in transfer_patched
    assert ('register_host_restore_plan(node, cd.host_value, mamba_pool_idx.unsqueeze(0))\n'
            '                # compact-diagnostics overlay\n'
            '                from sglang.srt.mem_cache.mamba_compact import compact_count\n'
            '                compact_count("host_restore_plans")\n'
            '                return [\n                    PoolTransfer(') in component_patched
    assert 'register_restore_request_node(req, node_id)' in core.read_text()
    assert Path(first['helper']).read_bytes() == helper_path.read_bytes()
    compile(transfer_patched, str(transfer), 'exec')
    compile(component_patched, str(component), 'exec')
    compile(core.read_text(), str(core), 'exec')


def test_real_patched_l2_loop_snapshots_before_callbacks(monkeypatch, tmp_path):
    if not ARCHIVE.is_file():
        pytest.skip('exp537 frozen runtime source archive is not available')
    with tarfile.open(ARCHIVE, 'r:gz') as archive:
        source = archive.extractfile('sglang/srt/mem_cache/l2_transfer.py').read().decode()
    source = installer._with_os_import(source)
    source = installer._replace(source, installer.RELEASE_ANCHOR, installer.RELEASE_INSERT)
    source = installer._replace(source, installer.SIBLING_SNAPSHOT_ANCHOR,
                                installer.SIBLING_SNAPSHOT_INSERT)
    source = installer._replace(source, installer.LAYER_DONE_ANCHOR,
                                installer.LAYER_DONE_INSERT)
    source = installer._replace(source, installer.TRANSFER_ANCHOR, installer.TRANSFER_INSERT)
    import ast
    import contextlib
    import os
    import sys
    import types

    module_ast = ast.parse(source)
    engine = next(node for node in module_ast.body
                  if isinstance(node, ast.ClassDef) and node.name == 'L2TransferEngine')
    method = next(node for node in engine.body
                  if isinstance(node, ast.FunctionDef) and node.name == 'submit_host_to_device')
    method_module = ast.Module(body=[ast.ImportFrom(
        module='__future__', names=[ast.alias(name='annotations')], level=0), method], type_ignores=[])
    ast.fix_missing_locations(method_module)
    timeline = []

    class Event:
        def record(self, *args):
            timeline.append('event_record')
        def wait(self, *args):
            timeline.append('start_wait')
        def synchronize(self):
            timeline.append('finish_sync')

    class Device:
        @contextlib.contextmanager
        def stream(self, stream):
            timeline.append('stream_enter')
            yield
            timeline.append('stream_exit')
    Device.Event = Event

    @contextlib.contextmanager
    def bind(_enabled):
        yield

    namespace = {'device_module': Device(), '_bind_tvm_ffi_to_current_torch_stream': bind,
                 'make_timing_event_pair': lambda: (Event(), Event(), False),
                 'TransferCompletion': lambda *items: items, 'os': os}
    exec(compile(method_module, '<frozen-l2-transfer-method>', 'exec'), namespace)
    helper = load('mamba_host_restore_real_loop', helper_path)
    helper._DONE = False
    helper._SNAPSHOT_ACTIVE = False
    helper._SNAPSHOT_PAIRS.clear()
    helper._SNAPSHOTS.clear()
    helper._SNAPSHOT_ERROR = None
    helper._PLANS.clear()
    helper._REQUEST_NODES.clear()
    monkeypatch.setenv('SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC', '1')
    root = SimpleNamespace(parent=None, key=None, id=0)
    node = SimpleNamespace(parent=root, key=(1, 2), id=1)
    helper.register_restore_request_node(SimpleNamespace(best_match_node=1, prefix_indices=[0], host_hit_length=1), 1)
    transfer = _transfer(1, 2)
    helper.register_host_restore_plan(node, transfer.host_indices, transfer.device_indices)
    transfer.host_pool.load_slot_siblings_to_device = lambda device_pool, host_indices, device_indices, backend: (
        device_pool.mamba_cache and transfer.host_pool.slot_sibling_specs[0].device_layers.__setitem__(
            (slice(None), 2), transfer.host_pool.slot_sibling_specs[0].host_buffer[:, 1]))
    def load_layer(device_pool, host_indices, device_indices, host_layer, backend, is_draft=False):
        device_pool.mamba_cache.temporal[host_layer, 2].copy_(transfer.host_pool.temporal_buffer[host_layer, 1])
        device_pool.mamba_cache.conv[0][host_layer, 2].copy_(transfer.host_pool.conv_buffer[0][host_layer, 1])
        timeline.append(f'copy:{host_layer}')
    transfer.host_pool.load_to_device_per_layer = load_layer
    original_siblings = helper.snapshot_restore_siblings
    original_layer = helper.snapshot_restore_layer
    original_begin = helper.begin_restore_snapshot
    def begin_on_transfer_stream(transfers, layer_num):
        assert 'stream_enter' in timeline and 'stream_exit' not in timeline
        assert 'start_wait' in timeline
        timeline.append('snapshot:begin')
        return original_begin(transfers, layer_num)
    monkeypatch.setattr(helper, 'begin_restore_snapshot', begin_on_transfer_stream)
    monkeypatch.setattr(helper, 'snapshot_restore_siblings',
                        lambda: (original_siblings(), timeline.append('snapshot:siblings')))
    monkeypatch.setattr(helper, 'snapshot_restore_layer',
                        lambda layer: (original_layer(layer), timeline.append(f'snapshot:{layer}')))
    records = []
    monkeypatch.setattr(helper, '_emit_restore_record', lambda record: records.append(record))
    # The patched method imports this exact helper module by its runtime name.
    packages = ['sglang', 'sglang.srt', 'sglang.srt.mem_cache']
    for package in packages:
        monkeypatch.setitem(sys.modules, package, types.ModuleType(package))
    monkeypatch.setitem(sys.modules, 'sglang.srt.mem_cache.mamba_host_restore_diagnostic', helper)
    class Engine:
        io_backend = 'torch'
        host_to_device_stream = object()
        def _start_event(self, start):
            return start or Event()
        def _record_stream(self, transfers, stream):
            timeline.append('record_stream')
    callbacks = []
    def on_layer_done(layer):
        callbacks.append(layer)
        timeline.append(f'callback:{layer}')
        if layer in {1, 4, 6}:
            device_layer = {1: 0, 4: 1, 6: 2}[layer]
            transfer.device_pool.mamba_cache.temporal[device_layer, 2, 0] += 50
        if layer == 0:
            transfer.host_pool.slot_sibling_specs[0].device_layers[3, 2, 0] += 50
    namespace['submit_host_to_device'](Engine(), [transfer], layer_num=7,
                                       on_layer_done=on_layer_done)
    assert callbacks == list(range(7))
    assert timeline.index('snapshot:siblings') < timeline.index('callback:0')
    for layer in (1, 4, 6):
        assert timeline.index(f'snapshot:{layer}') < timeline.index(f'callback:{layer}')
    assert records and records[0]['status'] == 'PASS'
    assert transfer.device_pool.mamba_cache.temporal[0, 2, 0] != transfer.host_pool.temporal_buffer[0, 1, 0]


def _run_verifier(monkeypatch, capfd, *, mismatch=False, position_mismatch=False,
                  sibling_mismatch=False, mutate_after_snapshot=False, node_mismatch=False):
    helper = load('mamba_host_restore_helper_case', helper_path)
    helper._PLANS.clear()
    helper._REQUEST_NODES.clear()
    helper._DONE = False
    helper._STARTED = False
    helper._SNAPSHOT_ACTIVE = False
    helper._SNAPSHOT_PAIRS.clear()
    helper._SNAPSHOTS.clear()
    helper._SNAPSHOT_ERROR = None
    helper._COUNTS.update(completed_copies=0, tensor_checks=0,
                          tensor_mismatches=0, position_mismatches=0)
    monkeypatch.setenv('SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC', '1')
    root = SimpleNamespace(parent=None, key=None, id=0)
    node = SimpleNamespace(parent=root, key=(11, 12), id=1)
    hit_key = (11, 12, 13) if position_mismatch else (11, 12)
    hit_node = SimpleNamespace(parent=root, key=hit_key, id=1)
    recurrent = _transfer(1, 2, mismatch=mismatch)
    if sibling_mismatch:
        recurrent.host_pool.slot_sibling_specs[0].device_layers[3, 2, 0] += 1
    helper.register_restore_request_node(SimpleNamespace(best_match_node=hit_node.id + int(node_mismatch), prefix_indices=[0], host_hit_length=len(hit_key) - 1), node.id)
    helper.register_host_restore_plan(node, recurrent.host_indices, recurrent.device_indices)
    assert helper.begin_restore_snapshot([recurrent], 7)
    helper.snapshot_restore_siblings()
    for layer_id in range(7):
        helper.snapshot_restore_layer(layer_id)
    if mutate_after_snapshot:
        recurrent.device_pool.mamba_cache.temporal[0, 2, 0] += 100

    class Event:
        synchronized = False

        def synchronize(self):
            self.synchronized = True

    event = Event()
    helper.verify_completed_host_restore([recurrent], event, layer_num=7)
    output = capfd.readouterr().out
    marker = next(line for line in output.splitlines()
                  if line.startswith('SGLANG_MAMBA_HOST_RESTORE '))
    import json
    return json.loads(marker.split(' ', 1)[1]), event


def test_completed_restore_checks_target_mamba_and_sibling_state(monkeypatch, capfd):
    record, event = _run_verifier(monkeypatch, capfd)
    assert event.synchronized
    assert record['status'] == 'PASS'
    assert record['completed_copies'] == 1
    assert record['tensor_checks'] == 7
    assert record['tensor_mismatches'] == 0
    assert record['position_mismatches'] == 0
    assert record['checkpoint_position'] == record['hit_position'] == 2
    assert record['checkpoint_node_id'] == record['hit_node_id'] == 1
    assert record['host_slot'] == 1 and record['device_slot'] in (2, 3)
    assert {pair['group'] for pair in record['slot_pairs']} == {'recurrent'}
    assert all(pair['checkpoint_position'] == pair['hit_position'] == 2
               for pair in record['slot_pairs'])
    assert [(m['model_layer'], m['host_layer']) for m in record['slot_pairs'][0]['layer_mappings']] == [(1, 0), (4, 1), (6, 2)]
    assert {'recurrent.temporal', 'recurrent.conv[0]', 'recurrent.sibling:ple_context',
            } <= set(record['state_components'])


def test_mismatch_is_warn_only_and_does_not_skip_completion(monkeypatch, capfd):
    record, event = _run_verifier(monkeypatch, capfd, mismatch=True, position_mismatch=True)
    assert event.synchronized
    assert record['status'] == 'WARN'
    assert record['completed_copies'] == 1
    assert record['tensor_mismatches'] == 1
    assert record['position_mismatches'] == 1


def test_target_sibling_uses_packed_host_layer_index(monkeypatch, capfd):
    record, event = _run_verifier(monkeypatch, capfd, sibling_mismatch=True)
    assert event.synchronized
    assert record['status'] == 'WARN'
    assert record['tensor_mismatches'] == 1
    target_pair = next(pair for pair in record['slot_pairs'] if pair['group'] == 'recurrent')
    assert target_pair['layer_mappings'][0]['host_layer'] == 0
    assert record['tensor_mismatches'] == 1  # Extra packed PLE layer 3 is checked too.


def test_boot_feature_marker_starts_before_restore(monkeypatch, capfd):
    helper = load('mamba_host_restore_boot_case', helper_path)
    helper._STARTED = False
    monkeypatch.setenv('SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC', '1')
    monkeypatch.setenv('SGLANG_MAMBA_HOST_RESTORE_ARM_FILE', '/tmp/not-created-mamba-arm')
    helper.start_diagnostic()
    helper.start_diagnostic()
    output = capfd.readouterr().out
    markers = [line for line in output.splitlines()
               if line.startswith('SGLANG_FEATURE mamba_host_restore_diagnostic ')]
    assert len(markers) == 1


def test_arm_file_gates_restore_plan_and_snapshot(monkeypatch, tmp_path):
    helper = load('mamba_host_restore_arm_case', helper_path)
    helper._DONE = False
    helper._SNAPSHOT_ACTIVE = False
    helper._SNAPSHOT_PAIRS.clear()
    helper._SNAPSHOTS.clear()
    helper._SNAPSHOT_ERROR = None
    helper._PLANS.clear()
    helper._REQUEST_NODES.clear()
    arm = tmp_path / 'mamba_restore_probe.arm'
    monkeypatch.setenv('SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC', '1')
    monkeypatch.setenv('SGLANG_MAMBA_HOST_RESTORE_ARM_FILE', str(arm))
    node = SimpleNamespace(parent=SimpleNamespace(parent=None, key=None), key=(1, 2), id=7)
    req = SimpleNamespace(parent=SimpleNamespace(parent=None, key=None), key=(1, 2), id=7)
    transfer = _transfer(1, 2)
    helper.register_restore_request_node(SimpleNamespace(best_match_node=7, prefix_indices=[0], host_hit_length=1), 7)
    helper.register_host_restore_plan(node, transfer.host_indices, transfer.device_indices)
    assert not helper._REQUEST_NODES and not helper._PLANS
    assert not helper.begin_restore_snapshot([transfer], 7)
    arm.touch()
    helper.register_restore_request_node(SimpleNamespace(best_match_node=7, prefix_indices=[0], host_hit_length=1), 7)
    helper.register_host_restore_plan(node, transfer.host_indices, transfer.device_indices)
    assert (1, 2) in helper._PLANS
    assert helper.begin_restore_snapshot([transfer], 7)
    assert not helper.begin_restore_snapshot([transfer], 7)


def test_snapshots_survive_later_destination_mutation(monkeypatch, capfd):
    record, event = _run_verifier(monkeypatch, capfd, mutate_after_snapshot=True)
    assert event.synchronized
    assert record['status'] == 'PASS'
    assert record['tensor_mismatches'] == 0


def test_full_model_record_retains_pass_and_layer_evidence(monkeypatch):
    import json
    helper = load('mamba_host_restore_long_record', helper_path)
    writes = []
    monkeypatch.setattr(helper.os, 'write', lambda fd, data: writes.append(data))
    mappings = [dict(model_layer=i*2,device_layer=i,host_layer=i) for i in range(36)]
    record = dict(status='PASS', rank=0, tensor_checks=148, tensor_mismatches=0,
                  layer_mappings=[dict(m,group='recurrent',host_slot=1,device_slot=2) for m in mappings],
                  slot_pairs=[dict(group='recurrent',layer_mappings=mappings),
                              dict(group='draft',layer_mappings=[dict(model_layer=0,device_layer=0,host_layer=36)])],
                  state_components=['recurrent.temporal','recurrent.conv[0]']*36)
    helper._emit_restore_record(record)
    assert len(writes)==1 and len(writes[0])<=4096
    parsed=json.loads(writes[0].decode().split(' ',1)[1])
    assert parsed['status']=='PASS'
    assert parsed['slot_pairs'][0]['layer_mappings'][-1]==[70,35,35]


def test_completed_one_shot_does_not_read_more_indices(monkeypatch):
    helper = load('mamba_host_restore_one_shot', helper_path)
    helper._DONE = True
    monkeypatch.setattr(helper,'_slots',lambda _:pytest.fail('Unexpected index synchronization'))
    helper.register_restore_request_node(SimpleNamespace(best_match_node=1, prefix_indices=[], host_hit_length=0), 1)
    helper.register_host_restore_plan(SimpleNamespace(id=1,parent=None,key=None),None,None)
    assert not helper._PLANS and not helper._REQUEST_NODES


def test_frozen_load_back_captures_request_match_separately(monkeypatch):
    """Exercise the frozen load-back method with integer match IDs."""
    import ast
    import os
    import sys
    import types

    if not ARCHIVE.is_file():
        pytest.skip('exp537 frozen runtime source archive is not available')
    with tarfile.open(ARCHIVE, 'r:gz') as archive:
        source = archive.extractfile(
            'sglang/srt/mem_cache/unified_cache/unified_tree_core.py').read().decode()
    source = installer._replace(installer._with_os_import(source),
                                installer.REQUEST_ANCHOR, installer.REQUEST_INSERT)
    tree = ast.parse(source)
    cls = next(item for item in tree.body if isinstance(item, ast.ClassDef)
               and any(isinstance(m, ast.FunctionDef) and m.name == 'build_load_back_spec'
                       for m in item.body))
    method = next(item for item in cls.body if isinstance(item, ast.FunctionDef)
                  and item.name == 'build_load_back_spec')
    module = ast.Module(body=[ast.ImportFrom(module='__future__',
                        names=[ast.alias(name='annotations')], level=0), method], type_ignores=[])
    ast.fix_missing_locations(module)
    helper = load('mamba_host_restore_frozen_match', helper_path)
    monkeypatch.setenv('SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC', '1')
    for package in ('sglang', 'sglang.srt', 'sglang.srt.mem_cache'):
        monkeypatch.setitem(sys.modules, package, types.ModuleType(package))
    monkeypatch.setitem(sys.modules, 'sglang.srt.mem_cache.mamba_host_restore_diagnostic', helper)
    root = SimpleNamespace(parent=None, key=None, id=0)
    checkpoint = SimpleNamespace(parent=root, key=tuple(range(8)), id=42)
    class Base:
        component_type = 'base'
        def build_hicache_transfers(self, node, phase):
            return [object()]
    class Mamba:
        component_type = 'mamba'
        def build_hicache_transfers(self, node, phase, mamba_pool_idx):
            helper.register_host_restore_plan(node, torch.tensor([1]), mamba_pool_idx.unsqueeze(0))
            return [object()]
    base, mamba = Base(), Mamba()
    core = SimpleNamespace(node_by_id=lambda node_id: checkpoint,
                           components_by_type={'base': base}, components=[base, mamba])
    ns = {'os': os, 'BASE_COMPONENT_TYPE': 'base',
          'CacheTransferPhase': SimpleNamespace(LOAD_BACK=1)}
    exec(compile(module, '<frozen-core>', 'exec'), ns)
    # The checkpoint and match deliberately disagree. Neither value is inferred
    # from the other, so the mismatch remains visible in the later record.
    req = SimpleNamespace(mamba_pool_idx=torch.tensor(2), best_match_node=77,
                          prefix_indices=torch.arange(5), host_hit_length=7)
    ns['build_load_back_spec'](core, 42, req)
    plan = helper._PLANS[(1, 2)]
    assert plan['node_id'] == 42 and plan['checkpoint_position'] == 8
    assert plan['request_node_id'] == 77 and plan['hit_position'] == 12


def test_bad_request_observer_warns_and_does_not_raise(monkeypatch, capfd):
    helper = load('mamba_host_restore_bad_match', helper_path)
    monkeypatch.setenv('SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC', '1')
    helper.register_restore_request_node(SimpleNamespace(best_match_node=None), 42)
    assert not helper._REQUEST_NODES
    assert 'WARN mamba_host_restore_match' in capfd.readouterr().out


def test_different_match_node_warns_even_when_positions_match(monkeypatch, capfd):
    record, event = _run_verifier(monkeypatch, capfd, node_mismatch=True)
    assert event.synchronized
    assert record['checkpoint_position'] == record['hit_position'] == 2
    assert record['checkpoint_node_id'] == 1 and record['hit_node_id'] == 2
    assert record['node_mismatches'] == 1 and record['status'] == 'WARN'
