"""Run the real default and native snapshot planner for accepted reply states."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]


def actual_function(path, name, namespace, class_name=None):
    tree = ast.parse(path.read_text())
    body = tree.body
    if class_name:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    for arg in node.args.args:
        arg.annotation = None
    node.returns = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), namespace)
    return namespace[name]


@pytest.mark.parametrize('flag,extra,expected', [
    ('0', {}, False), ('1', {}, True),
    ('1', {'offload_prompt_only': True}, False),
    ('0', {'offload_prompt_only': False}, True),
])
def test_default_controls_actual_aligned_reply_snapshot_store(monkeypatch, flag, extra, expected):
    monkeypatch.setenv('EXP515_PACKED_NATIVE_OFFLOAD', flag)
    init = actual_function(ROOT/'src/final/vllm/v1/kv_offload/base.py', '__init__',
        {'os': os, 'OffloadingKVEventsConfig': NS}, 'OffloadingSpec')
    spec = NS()
    init(spec, NS(extra_config=extra, enable_kv_cache_events=False,
        groups=[NS(tokens_per_block=1664)], cache=NS(tokens_per_hash=32, blocks_per_chunk=1)))
    cap = actual_function(ROOT/'src/final/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py',
        '_calc_num_offloadable_tokens', {}, 'OffloadingConnectorScheduler')
    source = ROOT/'src/final/vllm/v1/core/spec_reply_offload.py'
    namespace = {}
    key = actual_function(source, 'gpu_key', namespace)
    issued = []
    def issue(native, status, items, types):
        issued.extend(items)
        return {'job': 'accepted'}, True
    namespace['_issue'] = issue
    planner = actual_function(source, 'build_snapshot_jobs', namespace)
    req = NS(request_id='accepted-reply', num_prompt_tokens=46560, num_tokens=46817,
        block_hashes=[b'h'*32]*1464)
    block = NS(block_id=7)
    offer = NS(request=req, group=0, boundary=46592, block=block,
        key=key(req, 0, 46592, 32), identity=('accepted-reply', 0, 7, 46592))
    state = NS(req=req, max_offload_tokens=None, transfer_jobs=[])
    freed = []
    native = NS(_exp482_offers=[offer], _exp482_offer_ids={offer.identity},
        _req_status={req.request_id: state}, _jobs={},
        _exp482_pool=NS(free_blocks=freed.extend),
        config=NS(offload_prompt_only=spec.offload_prompt_only, tokens_per_hash=32,
            kv_group_configs=[NS(group_idx=0, tokens_per_chunk=1664)]))
    native._calc_num_offloadable_tokens = lambda status, count: cap(native, status, count)
    result = planner(native, ())
    assert bool(result) is expected
    assert bool(issued) is expected
    assert bool(freed) is not expected
