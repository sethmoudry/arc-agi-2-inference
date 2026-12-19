# SPDX-License-Identifier: Apache-2.0
"""Small, CPU-testable rules for the exp292 GDN final-state cache."""

import os


ENV_NAME = "EXP292_GDN_FINAL_STATE_CACHE"


def gdn_final_state_cache_enabled() -> bool:
    """Return the explicit exp292 cache switch value."""
    value = os.environ.get(ENV_NAME, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{ENV_NAME} must be 0 or 1, got {value!r}")
    return value == "1"


def sync_post_output_cache_position(
    *,
    enabled: bool,
    async_scheduling: bool,
    has_sampled_tokens: bool,
    computed_position: int,
) -> int | None:
    """Return the processed prefix for the synchronous post-output hook."""
    if not enabled or async_scheduling or not has_sampled_tokens:
        return None
    return computed_position


def final_state_checkpoint_plan(
    *,
    enabled: bool,
    cache_mode: str,
    block_size: int,
    hash_block_size: int,
    num_tokens: int,
    computed_position: int,
    request_tokens: int,
    prompt_tokens: int,
    num_in_flight_tokens: int,
    num_output_placeholders: int,
    num_speculative_blocks: int,
    cache_hit_alignment_tokens: int,
) -> tuple[tuple[int, int] | None, str]:
    """Plan a checkpoint only at a processed, reusable hash boundary.

    ``computed_position`` is the request's processed-token count after the
    worker output returns. ``num_tokens`` is the count that reached this
    manager after coordinator alignment. The equality check rejects rounded
    cache lengths and pre-forward predictions. This hook must run after a
    forward has completed and before request teardown.

    Returns:
        ``((boundary_tokens, state_block_index), "partial")`` for an interior
        hash boundary. Other results have no plan and a reason string. Full
        recurrent-block boundaries use the existing full-block cache path.
    """
    if not enabled:
        return None, "disabled"
    if cache_mode != "align":
        return None, "not_align_mode"
    if num_in_flight_tokens or num_output_placeholders:
        return None, "in_flight"
    # This is configured scratch capacity, not an unresolved draft count. The
    # synchronous post-output hook runs after the scheduler rolls rejected
    # draft tokens back. In-flight tokens and output placeholders stay guarded
    # above.
    if computed_position != num_tokens:
        return None, "position_mismatch"
    if num_tokens <= prompt_tokens:
        return None, "prompt_prefix"
    if num_tokens > request_tokens:
        return None, "not_committed"
    if block_size <= 0 or hash_block_size <= 0 or cache_hit_alignment_tokens <= 0:
        return None, "invalid_sizes"
    if block_size % hash_block_size != 0:
        return None, "incompatible_alignment"
    if num_tokens % hash_block_size != 0:
        return None, "not_hash_boundary"
    if num_tokens % cache_hit_alignment_tokens != 0:
        return None, "not_lookup_boundary"
    if num_tokens % block_size == 0:
        return None, "full_block"

    # A state after N processed tokens is stored in the block that owns token
    # N-1. This is the active block for an interior boundary.
    state_block_index = (num_tokens - 1) // block_size
    return (num_tokens, state_block_index), "partial"


def reply_end_prefix_cache_enabled() -> bool:
    """Enable the exp317 layer only with the exp292 post-forward hook."""
    name = "EXP317_REPLY_END_PREFIX_CACHE"
    value = os.environ.get(name, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1" and gdn_final_state_cache_enabled()


# EXP307_PREFIX_DIAGNOSTICS_V1
import functools as _exp307_functools
import json as _exp307_json


def _exp307_snapshot(manager, request, num_tokens):
    values = {
        "enabled": bool(manager._exp292_final_state_cache_enabled),
        "cache_mode": manager.mamba_cache_mode,
        "block_size": int(manager.block_size),
        "hash_block_size": int(manager.block_pool.hash_block_size),
        "num_tokens": int(num_tokens),
        "computed_position": int(request.num_computed_tokens),
        "request_tokens": int(request.num_tokens),
        "prompt_tokens": int(request.num_prompt_tokens),
        "num_in_flight_tokens": int(request.num_in_flight_tokens),
        "num_output_placeholders": int(request.num_output_placeholders),
        "num_speculative_blocks": int(manager.num_speculative_blocks),
        "cache_hit_alignment_tokens": int(manager.cache_hit_alignment_tokens),
    }
    finished = getattr(request, "is_finished", None)
    values["request_finished"] = bool(finished()) if callable(finished) else False
    return values


def _exp307_attempt_reason(manager, request, num_tokens, retention_interval):
    """Name the existing branch before the original manager executes it."""
    values = _exp307_snapshot(manager, request, num_tokens)
    checkpoint = manager._checkpoints.get(request.request_id)
    if checkpoint is not None:
        position, index = checkpoint
        if (retention_interval == 0 and num_tokens < request.num_prompt_tokens
                and position != request.shared_prefix_boundary):
            return values, "checkpoint_request_local"
        blocks = manager.req_to_blocks[request.request_id]
        if not 0 <= index < len(blocks):
            return values, "checkpoint_missing_block"
        if blocks[index].block_hash_num_tokens == position:
            return values, "checkpoint_already_registered"
        return values, "checkpoint_reserved_path"
    kwargs = {key: value for key, value in values.items() if key != "request_finished"}
    plan, reason = final_state_checkpoint_plan(**kwargs)
    if plan is not None:
        _, index = plan
        blocks = manager.req_to_blocks.get(request.request_id, [])
        if index >= len(blocks):
            reason = "missing_block"
        elif blocks[index].is_null:
            reason = "null_block"
    return values, reason


def _exp307_record(manager, request_id, snapshot, reason, registered):
    rows = getattr(manager, "_exp307_prefix_rows", None)
    if rows is None:
        rows = manager._exp307_prefix_rows = {}
    row = rows.setdefault(request_id, {"attempts": 0, "guard_counts": {},
                                      "terminal_attempt_seen": False})
    row["attempts"] += 1
    row["guard_counts"][reason] = row["guard_counts"].get(reason, 0) + 1
    row["last_attempt"] = dict(snapshot, guard=reason,
                               partial_registered_delta=registered)
    if snapshot.get("request_finished"):
        row["terminal_attempt_seen"] = True
        row["terminal_attempt"] = row["last_attempt"]


def install_exp307_prefix_diagnostics(manager_class, logger):
    """Instrument the actual pinned methods without substituting cache logic."""
    if getattr(manager_class, "_exp307_diagnostics_installed", False):
        return
    original_partial = manager_class._cache_partial_tail_block
    original_cache = manager_class.cache_blocks
    original_free = manager_class.pop_blocks_for_free

    @_exp307_functools.wraps(original_partial)
    def partial(self, request, num_tokens, retention_interval):
        snapshot, reason = _exp307_attempt_reason(
            self, request, num_tokens, retention_interval)
        before = self._exp292_final_state_cache_stats.get(
            request.request_id, {}).get("partial_registered", 0)
        try:
            result = original_partial(self, request, num_tokens, retention_interval)
        except Exception:
            _exp307_record(self, request.request_id, snapshot,
                           "manager_exception:" + reason, 0)
            raise
        after = self._exp292_final_state_cache_stats.get(
            request.request_id, {}).get("partial_registered", 0)
        registered = after - before
        if registered > 0:
            reason = "partial_registered"
        elif reason == "partial":
            reason = "block_pool_rejected" if result is None else "counter_not_incremented"
        _exp307_record(self, request.request_id, snapshot, reason, registered)
        return result

    @_exp307_functools.wraps(original_cache)
    def cache(self, request, num_tokens, *args, **kwargs):
        # The outer mode guard prevents _cache_partial_tail_block from running.
        # Record that real guard as well as the planner's interior guards.
        if self.mamba_cache_mode != "align":
            _exp307_record(self, request.request_id,
                           _exp307_snapshot(self, request, num_tokens),
                           "not_align_mode", 0)
        return original_cache(self, request, num_tokens, *args, **kwargs)

    @_exp307_functools.wraps(original_free)
    def free(self, request_id):
        row = getattr(self, "_exp307_prefix_rows", {}).pop(request_id, {})
        stats = dict(self._exp292_final_state_cache_stats.get(request_id, {}))
        terminal = row.get("terminal_attempt")
        guard = terminal["guard"] if terminal else (
            "reply_end_hook_missing" if row.get("attempts") else "no_cache_attempt")
        event = dict(row, schema_version=1, event="reply_boundary",
                     request_id=str(request_id),
                     kv_cache_group_id=int(self.kv_cache_group_id),
                     partial_registered=int(stats.get("partial_registered", 0)),
                     latest_boundary_tokens=int(stats.get("latest_boundary_tokens", 0)),
                     exp292_stats=stats, reply_end_guard=guard)
        logger.info("EXP307_PREFIX_BOUNDARY %s",
                    _exp307_json.dumps(event, sort_keys=True, separators=(",", ":")))
        return original_free(self, request_id)

    manager_class._cache_partial_tail_block = partial
    manager_class.cache_blocks = cache
    manager_class.pop_blocks_for_free = free
    manager_class._exp307_diagnostics_installed = True


# EXP429: strict flags, default off. Existing cache prerequisites still apply.
def exp429_enabled(name: str) -> bool:
    value = os.environ.get(name, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1" and reply_end_prefix_cache_enabled()


def boundary_hold_needed(
    *, enabled: bool, async_scheduling: bool, num_computed_tokens: int,
    num_prompt_tokens: int, num_output_placeholders: int, num_spec_tokens: int,
    hash_block_size: int, mamba_block_size: int,
) -> bool:
    """Drain the pending output before the next in-place state update."""
    return bool(
        enabled and async_scheduling and num_output_placeholders > 0
        and num_computed_tokens > num_prompt_tokens and num_spec_tokens == 0
        and hash_block_size > 0 and mamba_block_size > hash_block_size
        and mamba_block_size % hash_block_size == 0
        and num_computed_tokens % hash_block_size == 0
        and num_computed_tokens % mamba_block_size != 0
    )
