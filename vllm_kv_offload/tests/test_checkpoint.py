"""Exercise the real checkpoint guards for no-MTP and MTP2 modes."""
from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "src/final/vllm/v1/core/spec_reply_checkpoint.py"
WORKER = ROOT / "src/final/vllm/v1/worker/spec_reply_checkpoint.py"
EXP478 = "EXP478_SPEC_REPLY_CHECKPOINT"
EXP515 = "EXP515_PACKED_NATIVE_OFFLOAD"


def _load_checkpoint_helpers():
    tree = ast.parse(PATCH.read_text())
    wanted = {"checkpoint_copy_bias", "commit_reason", "initialize"}
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
            and node.name in wanted]
    namespace = {"os": os, "json": __import__("json"), "ENV_NAME": EXP478,
                 "logger": SimpleNamespace(
        info=lambda *args, **kwargs: None)}
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(PATCH), "exec"), namespace)
    return namespace


def _scheduler(num_spec_tokens: int, speculative_config):
    block_pool = object()
    manager = SimpleNamespace(
        num_speculative_blocks=num_spec_tokens,
        kv_cache_spec=SimpleNamespace(mamba_type=SimpleNamespace(name="GDN_ATTN")),
        mamba_cache_mode="align",
        kv_cache_group_id=0,
        block_size=128,
        cache_hit_alignment_tokens=32,
        block_pool=block_pool,
        use_eagle=False,
    )
    cache = SimpleNamespace(kv_offloading_size=None, enable_prefix_caching=True)
    parallel = SimpleNamespace(
        tensor_parallel_size=1, pipeline_parallel_size=1,
        distributed_executor_backend="mp", data_parallel_size=1,
        decode_context_parallel_size=1, prefill_context_parallel_size=1,
        nnodes=1, enable_dbo=False, ubatch_size=0,
        enable_batch_sharded_sampling=False,
    )
    cfg = SimpleNamespace(speculative_config=speculative_config,
                          parallel_config=parallel, cache_config=cache,
                          kv_transfer_config=None)
    coordinator = SimpleNamespace(single_type_managers=[manager],
                                  num_reprefillable_tokens=0)
    manager_pool = SimpleNamespace(block_pool=block_pool, coordinator=coordinator)
    return SimpleNamespace(
        vllm_config=cfg, cache_config=cache, kv_cache_manager=manager_pool,
        num_sampled_tokens_per_step=1, num_spec_tokens=num_spec_tokens,
        dynamic_sd_lookup=None, _exp292_gdn_final_state_cache_enabled=True,
        hash_block_size=32, mamba_partial_cache_hit=True,
        use_v2_model_runner=False, defer_block_free=False,
    )


class MTP:
    method = "mtp"

    @staticmethod
    def use_multi_module_mtp():
        return False


@pytest.mark.parametrize("packed_flag,expected", [("0", False), ("1", True)])
def test_actual_initialize_no_mtp_extension_is_flag_gated(monkeypatch, packed_flag, expected):
    helpers = _load_checkpoint_helpers()
    monkeypatch.setenv(EXP478, "1")
    monkeypatch.setenv(EXP515, packed_flag)
    monkeypatch.setenv("EXP317_REPLY_END_PREFIX_CACHE", "1")
    scheduler = _scheduler(0, None)
    if expected:
        helpers["initialize"](scheduler)
        assert scheduler._exp478_no_mtp_checkpoint is True
    else:
        with pytest.raises(ValueError, match="failed=.*single_module_mtp.*spec_mtp.*spec_tokens"):
            helpers["initialize"](scheduler)


@pytest.mark.parametrize("packed_flag", ["0", "1"])
def test_actual_initialize_mtp2_accepts_both_flags(monkeypatch, packed_flag):
    helpers = _load_checkpoint_helpers()
    monkeypatch.setenv(EXP478, "1")
    monkeypatch.setenv(EXP515, packed_flag)
    monkeypatch.setenv("EXP317_REPLY_END_PREFIX_CACHE", "1")
    scheduler = _scheduler(2, MTP())
    helpers["initialize"](scheduler)
    assert scheduler._exp478_no_mtp_checkpoint is False


def test_actual_commit_accepts_only_one_token_no_mtp_boundary():
    helpers = _load_checkpoint_helpers()
    commit_reason = helpers["commit_reason"]
    args = dict(start=11_647, scheduled=1, drafts=0, sampled=1,
                boundary=11_648, computed=11_648, request_tokens=11_648,
                prompt=32, in_flight=0, placeholders=0, stale=False, error=False)
    assert commit_reason(**args) == "rejected_boundary"
    assert commit_reason(**args, allow_no_mtp=True) == "ready"
    assert commit_reason(**{**args, "sampled": 2}, allow_no_mtp=True) == "rejected_boundary"


def _worker_validation_nodes():
    tree = ast.parse(WORKER.read_text())
    stage = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stage")
    stage_guard = next(n for n in ast.walk(stage) if isinstance(n, ast.If)
                       and "drafts != slots - 1" in ast.unparse(n.test))
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "snapshot_kernel")
    kernel_guard = next(n for n in ast.walk(kernel) if isinstance(n, ast.If)
                        and "sampled > NUM_SPEC + 1" in ast.unparse(n.test))
    snapshot = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "snapshot")
    return (stage_guard.test, kernel_guard.test, ast.unparse(snapshot),
            ast.unparse(kernel))


def test_actual_worker_source_accepts_one_state_slot_with_zero_drafts():
    stage_test, kernel_test, stage_source, kernel_source = _worker_validation_nodes()
    stage_ns = {
        "drafts": 0, "slots": 1, "scheduled": 1,
        "destinations": {0: 7}, "ctx": SimpleNamespace(mamba_group_ids=[0]),
        "requests": {"r": SimpleNamespace(num_computed_tokens=50, block_ids={0: [3]})},
        "req_id": "r", "start": 50,
        "output": SimpleNamespace(num_scheduled_tokens={"r": 1},
                                   scheduled_spec_decode_tokens={"r": []}),
    }
    stage_module = ast.Expression(body=stage_test)
    assert eval(compile(ast.fix_missing_locations(stage_module), str(WORKER), "eval"),
                stage_ns) is False

    kernel_ns = {"sampled": 1, "NUM_SPEC": 0, "bias": 0}
    kernel_module = ast.Expression(body=kernel_test)
    assert eval(compile(ast.fix_missing_locations(kernel_module), str(WORKER), "eval"),
                kernel_ns) is False
    assert "NUM_SPEC=slots - 1" in stage_source
    assert "NUM_SPEC + 1, bias" in kernel_source
