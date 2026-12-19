# SPDX-License-Identifier: Apache-2.0
"""EXP478: CPU rules and ownership for accepted MTP reply snapshots.

No vLLM, torch, or CUDA import is needed to test this module.
"""
import json
import logging
import os

ENV_NAME = "EXP478_SPEC_REPLY_CHECKPOINT"
logger = logging.getLogger(__name__)


def spec_reply_checkpoint_enabled() -> bool:
    value = os.environ.get(ENV_NAME, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{ENV_NAME} must be 0 or 1, got {value!r}")
    return value == "1"


def next_boundary(start: int, prompt: int, unit: int) -> int:
    if unit <= 0:
        raise ValueError("checkpoint unit must be positive")
    return (max(start, prompt) // unit + 1) * unit


def drain_needed(*, computed: int, prompt: int, in_flight: int,
                 placeholders: int, width: int, unit: int) -> bool:
    """Drain before a possible boundary window. Never shorten a draft window."""
    if not (in_flight or placeholders) or computed < prompt:
        return False
    lower = computed - max(in_flight, placeholders)
    return next_boundary(lower, prompt, unit) <= computed + width


def checkpoint_copy_bias(*, start: int, scheduled: int, drafts: int,
                         sampled: int, boundary: int,
                         allow_no_mtp: bool = False) -> int | None:
    """Select only a causal state within the accepted verification prefix.

    A window consumes the old bonus token and D drafts. M sampled tokens
    mean M-1 accepted drafts. State column j contains tokens through C+1+j.
    The newly sampled bonus token is NOT part of any state in this window.
    """
    if drafts < 0 or scheduled != drafts + 1 or not 1 <= sampled <= scheduled:
        return None
    if drafts == 0 and not allow_no_mtp:
        return None
    bias = boundary - start - 1
    if not 0 <= bias < sampled:
        return None
    return bias


def commit_reason(*, start: int, scheduled: int, drafts: int, sampled: int,
                  boundary: int, computed: int, request_tokens: int,
                  prompt: int, in_flight: int, placeholders: int,
                  stale: bool, error: bool,
                  allow_no_mtp: bool = False) -> str:
    if stale or error:
        return "stale_or_error"
    if in_flight or placeholders:
        return "not_drained"
    bias = checkpoint_copy_bias(start=start, scheduled=scheduled, drafts=drafts,
                                sampled=sampled, boundary=boundary,
                                allow_no_mtp=allow_no_mtp)
    if bias is None:
        return "rejected_boundary"
    if computed != start + sampled:
        return "position_mismatch"
    if not prompt < boundary <= min(computed, request_tokens):
        return "not_committed"
    return "ready"


def v2_commit_reason(*, status, boundary: int, scheduled: int, drafts: int,
                     sampled: int, request_tokens: int, prompt: int,
                     stale: bool, error: bool,
                     allow_no_mtp: bool = False) -> tuple[str, int | None]:
    """Check one FIFO output without using later queued token positions.

    The worker returns (actual_start << 32) | copied_boundary in one int64.
    A zero low word means that no state was copied. The committed request
    contains one unprocessed bonus token after this output. Later queued
    forwards change computed/placeholders, but not this committed token list.
    """
    if stale or error:
        return "stale_or_error", None
    if not isinstance(status, int) or status <= 0:
        return "worker_not_confirmed", None
    start, copied = divmod(status, 1 << 32)
    if start < prompt or request_tokens - 1 != start + sampled:
        return "position_mismatch", start
    if boundary <= start or boundary > start + scheduled:
        return "outside_window", start
    if checkpoint_copy_bias(start=start, scheduled=scheduled, drafts=drafts,
                            sampled=sampled, boundary=boundary,
                            allow_no_mtp=allow_no_mtp) is None:
        return "rejected_boundary", start
    if copied != boundary:
        return "worker_not_confirmed", start
    return "ready", start


def initialize(scheduler) -> None:
    """Reject unsupported flag-on configurations before any forward runs."""
    cfg = scheduler.vllm_config
    spec = cfg.speculative_config
    allow_no_mtp = (
        os.environ.get("EXP515_PACKED_NATIVE_OFFLOAD", "0") == "1"
        and spec is None
        and scheduler.num_spec_tokens == 0
    )
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    groups = [m for m in managers if hasattr(m, "num_speculative_blocks")]
    # Keep the root named-condition report. Follow-up 1 adds V2 and PLE
    # short-conv support without weakening the other safety conditions.
    native_offload = False
    if (os.environ.get(ENV_NAME, "0") == "1"
            and getattr(scheduler.cache_config, "kv_offloading_size", None) is not None):
        from vllm.v1.core import spec_reply_offload as exp482
        native_offload = exp482.native_config_supported(cfg, scheduler.cache_config)
    conditions = {
        "spec_mtp": allow_no_mtp or (spec is not None and spec.method == "mtp"),
        "single_module_mtp": allow_no_mtp or (
            spec is not None and not spec.use_multi_module_mtp()),
        # Every MP worker receives the same SchedulerOutput and logical block
        # IDs. Each builds copy buffers from its local ForwardContext. Worker
        # status collectives fence TP copies and reject rank disagreement.
        # Keep supported sizes explicit until each topology has a GPU check.
        "tp_supported": cfg.parallel_config.tensor_parallel_size in {1, 2, 4},
        "pp1": cfg.parallel_config.pipeline_parallel_size == 1,
        "mp_executor": cfg.parallel_config.distributed_executor_backend == "mp",
        "dp1": getattr(cfg.parallel_config, "data_parallel_size", 1) == 1,
        "dcp1": getattr(cfg.parallel_config, "decode_context_parallel_size", 1) == 1,
        "pcp1": getattr(cfg.parallel_config, "prefill_context_parallel_size", 1) == 1,
        "single_node": getattr(cfg.parallel_config, "nnodes", 1) == 1,
        "no_dbo": not getattr(cfg.parallel_config, "enable_dbo", False),
        # vLLM uses 0 as its default disabled value and 1 as a single batch.
        "ubatch_off": getattr(cfg.parallel_config, "ubatch_size", 0) in {0, 1},
        "no_batch_sharded_sampling": not getattr(
            cfg.parallel_config, "enable_batch_sharded_sampling", False),
        "no_kv_offload": native_offload or (
            getattr(scheduler.cache_config, "kv_offloading_size", None) is None
            and getattr(cfg, "kv_transfer_config", None) is None),
        "one_sampled_token": scheduler.num_sampled_tokens_per_step == 1,
        "spec_tokens": allow_no_mtp or scheduler.num_spec_tokens > 0,
        "fixed_drafts": scheduler.dynamic_sd_lookup is None,
        "no_adaptive_verification": not getattr(spec, "enable_adaptive_verification", False),
        "exp292": bool(scheduler._exp292_gdn_final_state_cache_enabled),
        "prefix_caching": bool(scheduler.cache_config.enable_prefix_caching),
        "mamba_partial_hit": bool(scheduler.mamba_partial_cache_hit),
        "no_reprefill_tail": scheduler.kv_cache_manager.coordinator.num_reprefillable_tokens == 0,
        "exp317": os.environ.get("EXP317_REPLY_END_PREFIX_CACHE", "0") == "1",
        "no_recoverssm": os.environ.get("VLLM_ARC3_GDN_RECOVERSSM", "0") == "0",
        "state_groups": bool(groups),
        "shared_state_schedule": len({m.block_size for m in groups}) <= 1,
    }
    for i, m in enumerate(groups):
        mamba_type = getattr(m.kv_cache_spec, "mamba_type", None)
        conditions[f"g{i}_align"] = m.mamba_cache_mode == "align"
        conditions[f"g{i}_state_type"] = getattr(mamba_type, "name", mamba_type) in {"GDN_ATTN", "SHORT_CONV"}
        conditions[f"g{i}_spec_blocks"] = m.num_speculative_blocks == scheduler.num_spec_tokens
        conditions[f"g{i}_alignment"] = m.cache_hit_alignment_tokens == scheduler.hash_block_size
        conditions[f"g{i}_block_multiple"] = m.block_size % scheduler.hash_block_size == 0
        conditions[f"g{i}_shared_pool"] = m.block_pool is scheduler.kv_cache_manager.block_pool
    attention_managers = [m for m in managers
                          if type(m).__name__ == "FullAttentionManager"]
    detail = {"tensor_parallel_size": cfg.parallel_config.tensor_parallel_size,
              "expert_parallel": bool(getattr(cfg.parallel_config,
                                               "enable_expert_parallel", False)),
              "data_parallel_size": getattr(cfg.parallel_config, "data_parallel_size", 1),
              "decode_context_parallel_size": getattr(
                  cfg.parallel_config, "decode_context_parallel_size", 1),
              "prefill_context_parallel_size": getattr(
                  cfg.parallel_config, "prefill_context_parallel_size", 1),
              "nnodes": getattr(cfg.parallel_config, "nnodes", 1),
              "num_spec_tokens": scheduler.num_spec_tokens,
              "hash_block_size": scheduler.hash_block_size,
              "reprefill": scheduler.kv_cache_manager.coordinator.num_reprefillable_tokens,
              "groups": [{"group_id": m.kv_cache_group_id, "mode": m.mamba_cache_mode,
                          "type": str(getattr(m.kv_cache_spec, "mamba_type", None)),
                          "spec_blocks": m.num_speculative_blocks, "block": m.block_size,
                          "align_tokens": m.cache_hit_alignment_tokens} for m in groups],
              "attention_groups": [{"group_id": m.kv_cache_group_id,
                                    "block": m.block_size,
                                    "eagle": m.use_eagle}
                                   for m in attention_managers]}
    supported = all(conditions.values())
    if not supported:
        failed = sorted(k for k, v in conditions.items() if not v)
        raise ValueError(f"{ENV_NAME}=1 requires MRV1 or MRV2, MP, TP1/2/4, "
                         "PP/DP/PCP/DCP=1, single-node, "
                         "no DBO/ubatching, batch-sharded sampling, or KV offload, single-module "
                         "MTP, fixed drafts, align GDN/SHORT_CONV, fine hash hits, EXP292/317, "
                         f"and no RecoverSSM or re-prefillable KV tail; failed={failed} detail={detail}")
    if native_offload:
        exp482.bind_scheduler(scheduler)
    if os.environ.get("EXP502_OFFLOAD_TRACE", "0") == "1":
        from vllm.v1.core import spec_reply_offload as exp482
        exp482.bind_trace_scheduler(scheduler)
    scheduler._exp478_managers = groups
    scheduler._exp478_no_mtp_checkpoint = allow_no_mtp
    for manager in groups:
        manager._exp478_spec_reply_checkpoint = True
        manager._exp478_pending = {}
        manager._exp478_pending_v2 = {}
        manager._exp478_retained = {}
    # Single-module draft KV has the same append-only accepted prefix as
    # target KV. Keep the coordinator's existing EAGLE replay margin.
    for manager in attention_managers:
        manager._exp478_spec_reply_checkpoint = True
    # Use the existing FIFO completion fence for abort and preemption too.
    # A detached snapshot can still receive a write after an abort.
    scheduler.defer_block_free = True
    logger.info("EXP478_SPEC_REPLY_CHECKPOINT %s", json.dumps(dict(
        detail, event="initialized", runner="v2" if scheduler.use_v2_model_runner else "v1"),
        sort_keys=True))


def hold_request(scheduler, request) -> bool:
    if scheduler.use_v2_model_runner:
        # V2 reads the actual start on the GPU and returns it with the copy
        # acknowledgement. Separate destinations need no scheduling wait.
        return False
    if any(request.request_id in m._exp478_pending
           for m in scheduler._exp478_managers):
        return True
    return drain_needed(
        computed=request.num_computed_tokens, prompt=request.num_prompt_tokens,
        in_flight=request.num_in_flight_tokens,
        placeholders=request.num_output_placeholders,
        width=1 + scheduler.num_spec_tokens, unit=scheduler.hash_block_size)


def prepare(scheduler, output) -> None:
    """Reserve separate destinations after admission and all preemptions.

    SchedulerOutput is a normal dataclass sent by pickle in the MP executor.
    Add this attribute only in flag-on steps that carry a snapshot. No field
    or serialized payload changes in the flag-off path.
    """
    plans = {}
    pool = scheduler.kv_cache_manager.block_pool
    managers = scheduler._exp478_managers
    for req_id, scheduled in output.num_scheduled_tokens.items():
        request = scheduler.requests[req_id]
        start = request.num_computed_tokens
        drafts = len(output.scheduled_spec_decode_tokens.get(req_id, ()))
        if ((not scheduler.use_v2_model_runner
             and (request.num_in_flight_tokens or request.num_output_placeholders))
                or start < request.num_prompt_tokens or drafts != scheduler.num_spec_tokens
                or scheduled != drafts + 1):
            continue
        lower = start
        if scheduler.use_v2_model_runner:
            lower -= max(request.num_in_flight_tokens, request.num_output_placeholders)
        boundary = next_boundary(lower, request.num_prompt_tokens,
                                 scheduler.hash_block_size)
        if boundary > start + scheduled:
            continue
        if pool.get_num_free_blocks() < len(managers):
            logger.info("EXP478_SPEC_REPLY_CHECKPOINT %s", json.dumps(
                {"event": "no_free_snapshot_blocks", "request_id": req_id}))
            continue
        blocks = pool.get_new_blocks(len(managers))
        destinations = {m.kv_cache_group_id: b.block_id
                        for m, b in zip(managers, blocks)}
        ticket = (scheduler.sched_step_seq, boundary, start, scheduled,
                  drafts, destinations)
        for manager, block in zip(managers, blocks):
            if scheduler.use_v2_model_runner:
                key = (req_id, scheduler.sched_step_seq)
                assert key not in manager._exp478_pending_v2
                manager._exp478_pending_v2[key] = (ticket, block)
                stats = manager._exp292_final_state_cache_stats.setdefault(req_id, {})
                stats["exp478_planned"] = stats.get("exp478_planned", 0) + 1
                depth = sum(k[0] == req_id for k in manager._exp478_pending_v2)
                stats["exp478_pending_peak"] = max(stats.get("exp478_pending_peak", 0), depth)
            else:
                assert req_id not in manager._exp478_pending
                manager._exp478_pending[req_id] = (ticket, block)
        plans[req_id] = ticket
    if plans:
        output.exp478_spec_reply_checkpoints = plans


def complete(scheduler, output, request, sampled: int, *, stale: bool,
             worker_status=None) -> None:
    req_id = request.request_id
    accepted_status = None
    if isinstance(worker_status, tuple) and len(worker_status) == 2:
        worker_status, accepted_status = worker_status
    if getattr(scheduler, "_exp482_native_offload", False):
        from vllm.v1.core import spec_reply_offload as exp482
        exp482.record_accepted_output(scheduler, output, request, sampled,
                                     stale=stale, worker_status=worker_status,
                                     accepted_status=accepted_status)
    ticket = getattr(output, "exp478_spec_reply_checkpoints", {}).get(req_id)
    if ticket is None:
        return
    seq, boundary, start, scheduled, drafts, destinations = ticket
    if scheduler.use_v2_model_runner:
        reason, actual_start = v2_commit_reason(
            status=worker_status, boundary=boundary, scheduled=scheduled,
            drafts=drafts, sampled=sampled, request_tokens=request.num_tokens,
            prompt=request.num_prompt_tokens, stale=stale,
            error=request.status.name in {"FINISHED_ERROR", "PREEMPTED"},
            allow_no_mtp=getattr(scheduler, "_exp478_no_mtp_checkpoint", False))
    else:
        actual_start = start
        reason = commit_reason(
            start=start, scheduled=scheduled, drafts=drafts, sampled=sampled,
            boundary=boundary, computed=request.num_computed_tokens,
            request_tokens=request.num_tokens, prompt=request.num_prompt_tokens,
            in_flight=request.num_in_flight_tokens,
            placeholders=request.num_output_placeholders, stale=stale,
            error=request.status.name in {"FINISHED_ERROR", "PREEMPTED"},
            allow_no_mtp=getattr(scheduler, "_exp478_no_mtp_checkpoint", False))
    for manager in scheduler._exp478_managers:
        pending_map = (manager._exp478_pending_v2 if scheduler.use_v2_model_runner
                       else manager._exp478_pending)
        pending_key = (req_id, seq) if scheduler.use_v2_model_runner else req_id
        pending = pending_map.get(pending_key)
        if pending is None or pending[0] != ticket:
            # Preemption/abort already moved this allocation to deferred frees.
            continue
        _, block = pending_map.pop(pending_key)
        stats = manager._exp292_final_state_cache_stats.setdefault(req_id, {})
        stats["exp478_" + reason] = stats.get("exp478_" + reason, 0) + 1
        if reason == "ready":
            key = manager.block_pool.cache_partial_block(
                request=request, block=block, num_tokens=boundary,
                kv_cache_group_id=manager.kv_cache_group_id,
                block_size=manager.block_size, replace_existing_hashes=True)
            if key is not None:
                manager.cached_blocks_this_step.add(key)
                manager._pending_boundary_state_offloads.append(
                    (req_id, manager.kv_cache_group_id, block, boundary))
                if getattr(scheduler, "_exp482_native_offload", False):
                    from vllm.v1.core import spec_reply_offload as exp482
                    exp482.queue_snapshot(scheduler, manager, request, block, boundary)
                # Pin two consecutive snapshots. EAGLE's attention replay
                # margin can make the newest boundary unavailable for lookup.
                retained = manager._exp478_retained.setdefault(req_id, [])
                retained.append(block)
                if len(retained) > 2:
                    manager.block_pool.free_blocks([retained.pop(0)])
                if boundary % manager.block_size:
                    stats["partial_registered"] = stats.get("partial_registered", 0) + 1
                stats["latest_boundary_tokens"] = boundary
                stats["exp478_registered"] = stats.get("exp478_registered", 0) + 1
                continue
        manager.block_pool.free_blocks([block])
    logger.info("EXP478_SPEC_REPLY_CHECKPOINT %s", json.dumps(
        {"event": reason, "request_id": req_id, "seq": seq,
         "start": actual_start, "planned_start": start,
         "boundary": boundary, "sampled": sampled,
         "in_flight": request.num_in_flight_tokens,
         "placeholders": request.num_output_placeholders,
         "drafts": drafts}, sort_keys=True))


def take_owned_blocks(manager, req_id):
    """Return snapshot ownership to the existing deferred-free path."""
    blocks = manager._exp478_retained.pop(req_id, [])
    for key in list(manager._exp478_pending_v2):
        if key[0] == req_id:
            blocks.append(manager._exp478_pending_v2.pop(key)[1])
    pending = manager._exp478_pending.pop(req_id, None)
    if pending is not None:
        blocks.append(pending[1])
    # The existing free path reverses this list. Evict the newest snapshot last.
    return blocks[::-1]


def finish_v2_output(async_output) -> None:
    """Read copy status only after AsyncOutput has waited for its copy event."""
    output = async_output.model_runner_output
    values = getattr(async_output, "_exp478_status_np", None)
    if values is None:
        return
    rows = values.tolist()
    if getattr(values, "ndim", 1) == 2:
        if values.shape != (len(output.req_ids), 2):
            raise RuntimeError("EXP515 accepted-boundary status shape differs")
        status = dict(zip(output.req_ids, (tuple(row) for row in rows)))
        invalid = any(value < 0 for row in rows for value in row)
    else:
        status = dict(zip(output.req_ids, rows))
        invalid = any(value < 0 for value in status.values())
    output.exp478_spec_reply_checkpoint_status = status
    # These references protect per-step pinned and GPU buffers until the copy
    # event completes. Never send GPU tensors back to the scheduler.
    del output._exp478_copy_owner
    del async_output._exp478_status_np
    if invalid:
        raise RuntimeError(f"EXP478 V2 checkpoint metadata mismatch: {status}")
