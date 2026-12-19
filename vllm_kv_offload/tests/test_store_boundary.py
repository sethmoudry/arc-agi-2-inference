"""Prove the native store cap and EXP515 whole-page margin from real source."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
OFFLOAD = ROOT / "src/final/vllm/v1/core/spec_reply_offload.py"
NATIVE_SCHEDULER = ROOT / "src/final/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
FLAG = "EXP515_PACKED_NATIVE_OFFLOAD"


def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing {name} in {path}")


def _actual_committed_tokens():
    node = _function(OFFLOAD, "committed_tokens")
    ns = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                 str(OFFLOAD), "exec"), ns)
    return ns["committed_tokens"]


def _actual_attention_limit(cap: int, page: int, drafts: int, enabled: bool) -> int:
    body = _function(OFFLOAD, "build_attention_jobs")
    assignment = next(n for n in ast.walk(body) if isinstance(n, ast.Assign)
                      and ast.unparse(n.targets[0]) == "limit"
                      and ast.unparse(n.value) == "cap // group.tokens_per_chunk")
    conditional = next(n for n in ast.walk(body) if isinstance(n, ast.If)
                       and "EXP515_FLAG" in ast.unparse(n.test)
                       and "mutable_tail" in ast.unparse(n))
    group = SimpleNamespace(tokens_per_chunk=page)
    native = SimpleNamespace(_exp482_num_spec_tokens=drafts)
    ns = {"cap": cap, "group": group, "native": native,
          "os": SimpleNamespace(environ={FLAG: "1" if enabled else "0"}),
          "EXP515_FLAG": FLAG, "max": max, "int": int}
    module = ast.Module(body=[assignment, conditional], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(OFFLOAD), "exec"), ns)
    return ns["limit"]


def _actual_native_cap():
    tree = ast.parse(NATIVE_SCHEDULER.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "OffloadingConnectorScheduler")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_calc_num_offloadable_tokens")
    ns = {}
    module = ast.Module(body=[method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(NATIVE_SCHEDULER), "exec"), ns)
    return ns["_calc_num_offloadable_tokens"]


def test_committed_token_cap_excludes_unprocessed_bonus_and_outstanding_work():
    committed = _actual_committed_tokens()
    req = SimpleNamespace(num_computed_tokens=20_000, num_in_flight_tokens=4,
                          num_output_placeholders=2, num_tokens=19_999,
                          num_prompt_tokens=100)
    assert committed(req) == 19_996
    native_cap = _actual_native_cap()
    native = SimpleNamespace(config=SimpleNamespace(offload_prompt_only=False))
    status = SimpleNamespace(req=req, max_offload_tokens=None)
    assert native_cap(native, status, committed(req)) == 19_996


@pytest.mark.parametrize("drafts", [0, 2])
def test_exp515_keeps_boundary_page_when_tail_is_committed(drafts):
    page = 1_664
    boundary = 10 * page
    cap = boundary + 223
    limit = _actual_attention_limit(cap, page, drafts, enabled=True)
    # Whole pages only, and the newest page ends before the D+1 mutable tail.
    assert limit == 10
    assert limit * page <= cap - (drafts + 1)


def test_exp515_margin_does_not_store_page_inside_mutable_tail():
    page = 1_664
    boundary = 10 * page
    cap = boundary + 2
    assert _actual_attention_limit(cap, page, 2, enabled=True) == 9


def test_flag_off_preserves_legacy_full_page_margin():
    page = 1_664
    cap = 10 * page + 223
    assert _actual_attention_limit(cap, page, 0, enabled=False) == 9


def test_scheduler_width_is_bound_to_native_store_planner():
    bind = _function(OFFLOAD, "bind_scheduler")
    source = ast.unparse(bind)
    assert "native._exp482_num_spec_tokens = scheduler.num_spec_tokens" in source
    assert "committed_tokens(req)" in ast.unparse(_function(OFFLOAD, "build_attention_jobs"))
    assert "num_spec_tokens = vllm_config.num_speculative_tokens" in (
        ROOT / "src/final/vllm/v1/core/sched/scheduler.py"
    ).read_text()
