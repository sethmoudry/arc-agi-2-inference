"""Run the fixed address and capacity code with small CPU fixtures."""
import ast
import copy
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

FINAL = Path(__file__).resolve().parents[1] / 'src/final/vllm'


def function(path, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.returns = None
    for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
        arg.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), namespace)
    return namespace[name]


class Spec:
    def __init__(self, size):
        self.page_size_bytes = size


class Uniform:
    def __init__(self, sizes):
        self.kv_cache_specs = {str(i): Spec(size) for i, size in enumerate(sizes)}

    @property
    def page_size_bytes(self):
        return sum(s.page_size_bytes for s in self.kv_cache_specs.values())


def capacity_functions():
    ns = dict(UniformTypeKVCacheSpecs=Uniform, copy=copy, os=os)
    flatten = function(FINAL/'v1/core/kv_cache_utils.py', 'generate_scheduler_kv_cache_config', ns)
    measure = function(FINAL/'distributed/kv_transfer/kv_connector/v1/offloading/config.py', '_group_kv_bytes_per_block', ns)
    return flatten, measure


def test_scheduler_and_worker_use_same_capacity(monkeypatch):
    monkeypatch.setenv('EXP515_PACKED_NATIVE_OFFLOAD', '1')
    flatten, measure = capacity_functions()
    groups = [NS(kv_cache_spec=Uniform([458752]*6), layer_names=list(range(6))) for _ in range(6)]
    groups += [NS(kv_cache_spec=Uniform([458752]), layer_names=[0]),
               NS(kv_cache_spec=Uniform([14336]+[229376]*12+[14336]*11), layer_names=list(range(24)))]
    cfg = NS(num_blocks=2000, hisparse_host_num_blocks=None, kv_cache_groups=groups)
    scheduler = flatten([cfg])
    assert sum(map(measure, groups)) == sum(map(measure, scheduler.kv_cache_groups)) == 19_898_368
    assert (48*1024**3)//(4*sum(map(measure, groups))) == 647
    assert scheduler.kv_cache_groups[-1]._exp515_unflattened_page_size_bytes == 2_924_544


def test_capacity_flag_off_keeps_old_result(monkeypatch):
    monkeypatch.delenv('EXP515_PACKED_NATIVE_OFFLOAD', raising=False)
    flatten, measure = capacity_functions()
    group = NS(kv_cache_spec=Uniform([10, 30]), layer_names=['a', 'b'])
    scheduler = flatten([NS(num_blocks=2, hisparse_host_num_blocks=None, kv_cache_groups=[group])])
    assert not hasattr(scheduler.kv_cache_groups[0], '_exp515_unflattened_page_size_bytes')
    assert measure(scheduler.kv_cache_groups[0]) == 20


def test_actual_stride_selects_independent_owner_bytes(monkeypatch):
    worker = FINAL/'distributed/kv_transfer/kv_connector/v1/offloading/worker.py'
    tree = ast.parse(worker.read_text())
    node = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'block_stride_bytes' for t in n.targets))
    expr = compile(ast.Expression(node), str(worker), 'eval')
    class MambaSpec: pass
    class AttentionSpec: pass
    stride, page, width, block = 2_924_544, 458_752, 408_576, 3
    ns = dict(ref=NS(stride=lambda _: stride), elem_size=1, page=page,
              layer_kv_cache_spec=MambaSpec(), MambaSpec=MambaSpec, AttentionSpec=AttentionSpec, os=os)
    monkeypatch.setenv('EXP515_PACKED_NATIVE_OFFLOAD', '1')
    actual = eval(expr, ns)
    monkeypatch.setenv('EXP515_PACKED_NATIVE_OFFLOAD', '0')
    old = eval(expr, ns)
    assert (actual, old) == (stride, page)
    source = bytearray(stride*4)
    owner = bytes([0x5a])*width
    source[block*stride:block*stride+width] = owner
    stored = source[block*actual:block*actual+width]
    assert stored == owner
    assert source[block*old:block*old+width] != owner
    restored = bytearray(len(source))
    restored[block*actual:block*actual+width] = stored
    assert restored[block*stride:block*stride+width] == owner
    assert restored[block*stride-1] == restored[block*stride+width] == 0


def test_overlap_validation_uses_each_cache_group():
    helper = FINAL/'v1/core/spec_reply_offload.py'
    ns = {}
    function(helper, '_view_slab_key', ns)
    validate = function(helper, 'validate_packed_partition', ns)
    storage = NS(_cdata=1, data_ptr=lambda: 0)
    def view(offset, width):
        return NS(untyped_storage=lambda: storage, stride=lambda _: 2_924_544,
                  shape=(2, width), data_ptr=lambda: offset)
    recurrent = [('state0', view(0, 458752)), ('state1', view(458752, 458752))]
    attention = [('index', view(0, 14336)), ('main', view(172032, 229376))]
    validate(recurrent)
    validate(attention)
    with pytest.raises(ValueError, match='overlap'):
        validate(recurrent + attention)
    worker = (FINAL/'distributed/kv_transfer/kv_connector/v1/offloading/worker.py').read_text()
    assert 'for group in selected_groups:' in worker
    assert 'name: tensors_per_block[name]' in worker
