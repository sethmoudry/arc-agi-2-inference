# SPDX-License-Identifier: Apache-2.0
"""EXP482 v2: committed, whole-page native CPU offload.

Fine and raw prompt recurrent states remain GPU-only. Never export a partial attention
page: its unused bytes can hold rejected drafts. This module imports no GPU
library. The connector supplies its stock transfer and job types.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import os
import time

logger = logging.getLogger(__name__)
FLAG = "EXP478_SPEC_REPLY_CHECKPOINT"
EXP515_FLAG = "EXP515_PACKED_NATIVE_OFFLOAD"
ACCEPTED_FLAG = "EXP515_ACCEPTED_TOKEN_OFFLOAD"


def enabled(config):
    cache = config.cache_config
    return (os.environ.get(FLAG, "0") == "1"
            and getattr(cache, "kv_offloading_size", None) is not None
            and getattr(cache, "kv_offloading_backend", "native") == "native")


def native_config_supported(config, cache):
    """Only the built-in native CPU connector is an exception to EXP480."""
    transfer = getattr(config, "kv_transfer_config", None)
    size = getattr(cache, "kv_offloading_size", None)
    extra = getattr(transfer, "kv_connector_extra_config", {}) or {}
    return (os.environ.get(FLAG, "0") == "1"
            and isinstance(size, (int, float)) and not isinstance(size, bool)
            and math.isfinite(size) and size > 0
            and getattr(cache, "kv_offloading_backend", "native") == "native"
            and getattr(transfer, "kv_connector", None) == "OffloadingConnector"
            and getattr(transfer, "kv_role", "kv_both") == "kv_both"
            and not getattr(transfer, "kv_connector_module_path", None)
            and extra.get("spec_name", "CPUOffloadingSpec") == "CPUOffloadingSpec"
            and not extra.get("spec_module_path")
            and not extra.get("cache_policy_module_path")
            and not extra.get("canonical_layout", False)
            and extra.get("blocks_per_chunk", 1) == 1
            and "block_size" not in extra
            and os.environ.get("VLLM_USE_SIMPLE_KV_OFFLOAD", "0") == "0")


def configure_connector(connector, spec, config, kv_config):
    if not native_config_supported(config, config.cache_config):
        raise ValueError("EXP482 requires the built-in native CPU OffloadingConnector")
    if (type(spec).__name__ != "CPUOffloadingSpec"
            or spec.blocks_per_chunk != 1 or spec.replicated_layout
            or spec.config.canonical_layout
            or connector.config.num_workers != config.parallel_config.tensor_parallel_size):
        raise ValueError("EXP482 requires one block per chunk and rank-local native pages")
    selected = {g.group_idx for g in connector.config.kv_group_configs}
    if selected != set(kv_config.prefix_cacheable_group_ids):
        raise ValueError("EXP482 requires all prefix-cacheable groups in native offload")
    for group in connector.config.kv_group_configs:
        kv_spec = group.kv_cache_spec
        name = type(kv_spec).__name__
        if name == "MambaSpec":
            # Recurrent group: export only sanitized aligned snapshots. GDN and
            # SHORT_CONV both use align-mode Mamba caches with a COW source, so
            # the open speculative tail is never exported.
            kind = getattr(kv_spec.mamba_type, "name", kv_spec.mamba_type)
            good = (kind in {"GDN_ATTN", "SHORT_CONV"}
                    and getattr(kv_spec, "mamba_cache_mode", "none") == "align"
                    and group.requires_cow_source)
        else:
            # Attention group: FullAttentionSpec or its MLAAttentionSpec
            # subclass (DSv4 compressed cache and the fp8 e4m3 indexer share
            # this class with different cache_role). Both are prefix-cacheable
            # and never need a COW source. CircularBufferSpec (QSA ring) is NOT
            # prefix-cacheable, so it never enters kv_group_configs; if it did,
            # the selected != prefix_cacheable_group_ids guard above would fire.
            good = name in ("FullAttentionSpec", "MLAAttentionSpec") and not group.requires_cow_source
        if (not good or group.tokens_per_block != group.tokens_per_chunk
                or group.tokens_per_block % connector.config.tokens_per_hash):
            raise ValueError("EXP482 unsupported native cache group: " + str(group.group_idx))
    # These native pages contain only committed inputs. The EXP515 store
    # planner excludes the D+1 mutable token tail before whole-page flooring.
    # Applying a second, whole-page EAGLE drop at lookup can move the hit
    # behind the only accepted recurrent snapshot and turn every hit into a
    # miss. Keep the legacy drop when EXP515 is off.
    groups = connector.config.kv_group_configs
    if os.environ.get(EXP515_FLAG, "0") == "1":
        groups = tuple(group._replace(is_eagle_group=False)
                       if getattr(group, "is_eagle_group", False) else group
                       for group in groups)
    connector.config = connector.config._replace(
        supports_partial_tail=False, kv_group_configs=groups)
    connector._exp482_native = True
    connector._exp482_pool = None
    connector._exp482_offers = []
    connector._exp482_offer_ids = set()
    connector._exp482_pins = {}
    logger.info("EXP482_OFFLOAD %s", json.dumps({"event": "initialized",
        "workers": connector.config.num_workers, "partial_tail": False,
        "groups": [g.group_idx for g in connector.config.kv_group_configs],
        "recurrent_groups": [g.group_idx for g in connector.config.kv_group_configs if g.requires_cow_source],
        "block_sizes": [g.tokens_per_block for g in connector.config.kv_group_configs]}, sort_keys=True))


def bind_scheduler(scheduler):
    connector = scheduler.connector
    native = getattr(connector, "connector_scheduler", None)
    if (type(connector).__name__ != "OffloadingConnector"
            or native is None or not getattr(native, "_exp482_native", False)):
        raise ValueError("EXP482 native offload guard was not installed")
    pool = scheduler.kv_cache_manager.block_pool
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    for group in native.config.kv_group_configs:
        manager = managers[group.group_idx]
        if (manager.block_size != group.tokens_per_block
                or manager.kv_cache_group_id != group.group_idx
                or manager.block_pool is not pool):
            raise ValueError("EXP482 scheduler/native group block sizes or pools differ")
    if scheduler.hash_block_size != native.config.tokens_per_hash:
        raise ValueError("EXP482 scheduler/native hash units differ")
    native._exp482_pool = pool
    # The native store planner uses this count to protect the speculative
    # attention tail. The scheduler owns the authoritative mode-specific value.
    native._exp482_num_spec_tokens = scheduler.num_spec_tokens
    native._exp515_accepted_token_offload = accepted_boundary_enabled(native)
    scheduler._exp482_native_offload = True
    scheduler._exp482_offload = native


def committed_tokens(request):
    """Prior completed inputs. Exclude the unprocessed sampled bonus token.

    num_computed_tokens includes queued work. Subtract outstanding work,
    then cap at the accepted token list. On preemption this becomes zero.
    This deliberately does not include the step about to run.
    """
    done = request.num_computed_tokens - max(request.num_in_flight_tokens,
                                            request.num_output_placeholders)
    return max(0, min(done, request.num_tokens - 1))


def accepted_boundary_enabled(native):
    """Opt-in accepted-output proof. Keep the validated no-MTP path intact."""
    return (os.environ.get(EXP515_FLAG, "0") == "1"
            and os.environ.get(ACCEPTED_FLAG, "0") == "1"
            and getattr(native, "_exp482_num_spec_tokens", 0) > 0)


def record_accepted_output(scheduler, output, request, sampled, *, stale=False,
                           worker_status=None, accepted_status=None):
    """Publish the target input frontier only after its FIFO output completes.

    The scheduler has removed rejected drafts and appended accepted output IDs
    before this hook runs. The final sampled token is an unprocessed bonus.
    No queued position or planned verification width can advance this proof.
    """
    native = getattr(scheduler, "_exp482_offload", None)
    if native is None or not getattr(native, "_exp515_accepted_token_offload", False):
        return
    invalid = stale or getattr(request.status, "name", "") in {"FINISHED_ERROR", "PREEMPTED"}
    req_id = request.request_id
    scheduled = output.num_scheduled_tokens.get(req_id, 0)
    drafts = len(output.scheduled_spec_decode_tokens.get(req_id, ()))
    seq = scheduler.processed_step_seq
    old = getattr(request, "_exp515_accepted_frontier", None)
    generation = getattr(request, "num_preemptions", 0)
    if getattr(request, "_exp515_accepted_generation", generation) != generation:
        old = None
        request._exp515_accepted_frontier = None
    if invalid:
        request._exp515_accepted_frontier = None
        return
    # A non-final prefill has no verifier result. It cannot publish a frontier.
    if sampled == 0:
        return
    end = request.num_tokens - 1
    invalid = (not isinstance(sampled, int) or isinstance(sampled, bool)
               or not 1 <= sampled <= drafts + 1 or scheduled < sampled
               or end < request.num_prompt_tokens or seq <= 0
               or (old is not None and (seq <= old[0] or end < old[1])))
    # Every new-mode output needs the worker's actual start/end acknowledgement.
    if (not isinstance(accepted_status, int) or isinstance(accepted_status, bool)
            or accepted_status <= 0):
        invalid = True
    else:
        actual_start, actual_end = divmod(accepted_status, 1 << 32)
        invalid = invalid or actual_start > actual_end or actual_end != end
    if worker_status is not None:
        if not isinstance(worker_status, int) or worker_status < 0:
            invalid = True
        elif worker_status > 0:
            start, copied = divmod(worker_status, 1 << 32)
            invalid = invalid or end != start + sampled or copied > end
    if invalid:
        request._exp515_accepted_frontier = None
        return
    request._exp515_accepted_frontier = (seq, end)
    request._exp515_accepted_generation = generation
    trace_event("accepted_output_boundary", request_id=req_id, seq=seq,
                boundary=end, generation=generation, sampled=sampled, drafts=drafts,
                scheduled=scheduled, actual_start=actual_start, worker_confirmed=True)


def accepted_prefix_tokens(native, request):
    """Cap export at a completed target output, never at draft input rows."""
    cap = committed_tokens(request)
    if not getattr(native, "_exp515_accepted_token_offload", False):
        return cap
    proof = getattr(request, "_exp515_accepted_frontier", None)
    if (proof is None or cap <= 0
            or getattr(request, "_exp515_accepted_generation", None)
            != getattr(request, "num_preemptions", 0)):
        return 0
    return max(0, min(cap, proof[1], request.num_tokens - 1))


def gpu_key(request, group, boundary, hash_unit):
    if boundary <= 0 or boundary % hash_unit:
        return None
    idx = boundary // hash_unit - 1
    if idx >= len(request.block_hashes):
        return None
    # This is the native BlockHashWithGroupId / OffloadKey byte encoding.
    return request.block_hashes[idx] + group.to_bytes(4, "big", signed=False)


def valid_source(pool, block, key, boundary, *, recurrent):
    if block.is_null or key is None:
        return False
    if not pool.cached_block_hash_to_block.contain(key, block.block_id):
        return False  # Also rejects a freed/reallocated raw hand-off (ABA).
    if block.block_hash_num_tokens != boundary:
        return False
    return True


@dataclass
class Offer:
    request: object
    group: int
    block: object
    boundary: int
    key: bytes
    identity: tuple


def queue_snapshot(scheduler, manager, request, block, boundary):
    """Queue only sanitized detached reply snapshots, never prompt pages."""
    native = scheduler._exp482_offload
    if boundary <= request.num_prompt_tokens or boundary % manager.block_size:
        return  # Prompt pages and partial pages are not safe recurrent sources.
    _queue(native, request, manager.kv_cache_group_id, block, boundary)


def _queue(native, request, group, block, boundary):
    key = gpu_key(request, group, boundary, native.config.tokens_per_hash)
    identity = (id(request), group, block.block_id, boundary)
    if identity in native._exp482_offer_ids:
        return
    if not valid_source(native._exp482_pool, block, key, boundary, recurrent=True):
        return
    # Own a separate reference before the request can finish or shed snapshots.
    native._exp482_pool.touch([block])
    native._exp482_offer_ids.add(identity)
    native._exp482_offers.append(Offer(request, group, block, boundary, key, identity))


def capture_finish(scheduler, request):
    """Refuse raw prompt recurrent pages; detached snapshots use queue_snapshot."""
    del scheduler, request


def capture_handoffs(scheduler, handoffs):
    """Refuse stock Mamba handoffs because their conv speculative tail is raw."""
    del scheduler, handoffs



def _issue(native, status, items, types):
    """Issue stock TransferJobs. Each item already owns one source pin."""
    TransferJob, TransferJobStatus, GPULoadStoreSpec = types
    pool = native._exp482_pool
    order = {group.group_idx: i for i, group in enumerate(native.config.kv_group_configs)}
    items = sorted(items, key=lambda item: (order[item[0]], item[2]))
    keys = [item[3] for item in items]
    transferred = set()
    try:
        for group, block, boundary, key in items:
            status.req_context.set_offload_key_position(key, boundary)
        if len(set(keys)) != len(keys):
            raise ValueError("EXP482 duplicate keys in one native store")
        if status.transfer_jobs and any(not native._jobs[j].is_store
                                        for j in status.transfer_jobs):
            return {}, False
        result = native.manager.prepare_store(keys, status.req_context)
        if result is None:
            return {}, False
        wanted = set(result.keys_to_store)
        selected_indices = [i for i, item in enumerate(items) if item[3] in wanted]
        selected = [items[i] for i in selected_indices]
        if (wanted != {item[3] for item in selected}
                or list(result.keys_to_store) != [item[3] for item in selected]):
            raise RuntimeError("EXP482 native store returned foreign or reordered keys")
        if not selected:
            return {}, True
        groups = native.config.kv_group_configs
        sizes, indices, source = [0]*len(groups), [0]*len(groups), []
        for i, group in enumerate(groups):
            for gid, block, boundary, key in selected:
                if gid != group.group_idx:
                    continue
                if sizes[i] == 0:
                    indices[i] = boundary // group.tokens_per_block - 1
                sizes[i] += 1
                source.append(block.block_id)
                native._events_tracker.record_store(status.req, group,
                    boundary // group.tokens_per_chunk - 1, key)
        job_id = native._generate_job_id()
        native._jobs[job_id] = TransferJobStatus(req_id=status.req.request_id,
            pending_count=native.config.num_workers, keys=wanted, is_store=True,
            # The transfer needs one source entry per item, but the pending
            # fence is keyed by physical block ID. A shared block can appear
            # in more than one group, so register each allocation only once.
            fenced_block_ids=list(dict.fromkeys(source)))
        status.transfer_jobs.add(job_id)
        for block_id in source:
            native._block_id_to_pending_jobs.setdefault(block_id, set()).add(job_id)
        # Transfer pin ownership only after the job exists. Keep the pins
        # until the native scheduler receives ALL rank completion events.
        native._exp482_pins[job_id] = [item[1] for item in selected]
        transferred.update(selected_indices)
        job = TransferJob(req_id=status.req.request_id,
            src_spec=GPULoadStoreSpec(source, group_sizes=sizes, block_indices=indices),
            dst_spec=result.store_spec)
        logger.info("EXP482_OFFLOAD %s", json.dumps({"event": "store_queued",
            "request_id": status.req.request_id, "job": job_id,
            "workers": native.config.num_workers, "block_ids": source,
            "prompt_tokens": status.req.num_prompt_tokens,
            "boundaries": [item[2] for item in selected],
            "groups": [item[0] for item in selected]}, sort_keys=True))
        trace_event("store_queued", request_id=status.req.request_id, job=job_id,
                    keys=[item[3].hex() for item in selected], block_ids=source,
                    groups=[item[0] for item in selected], boundaries=[item[2] for item in selected])
        return {job_id: job}, True
    finally:
        # Count ownership per item. Two group references may alias one block.
        # A subset store must release exactly the pins it did not take.
        pool.free_blocks([item[1] for i, item in enumerate(items) if i not in transferred])


def build_snapshot_jobs(native, types):
    offers, native._exp482_offers = native._exp482_offers, []
    result = {}
    for offer in offers:
        native._exp482_offer_ids.discard(offer.identity)
        status = native._req_status.get(offer.request.request_id)
        if (status is None or status.req is not offer.request
                or gpu_key(status.req, offer.group, offer.boundary,
                           native.config.tokens_per_hash) != offer.key
                or offer.boundary > status.req.num_tokens - 1):
            native._exp482_pool.free_blocks([offer.block])
            continue
        if status.transfer_jobs and any(not native._jobs[j].is_store
                                        for j in status.transfer_jobs):
            native._exp482_offers.append(offer)
            native._exp482_offer_ids.add(offer.identity)
            continue
        # The detached snapshot is immutable. Its CPU publication supplied
        # the completion proof. No optimistic scheduler count is consulted.
        group = next(g for g in native.config.kv_group_configs if g.group_idx == offer.group)
        cap = native._calc_num_offloadable_tokens(status, status.req.num_tokens - 1)
        if getattr(native, "_exp515_accepted_token_offload", False):
            cap = min(cap, accepted_prefix_tokens(native, status.req))
        if offer.boundary > cap or offer.boundary % group.tokens_per_chunk:
            native._exp482_pool.free_blocks([offer.block])
            continue
        jobs, _ = _issue(native, status,
            [(offer.group, offer.block, offer.boundary, offer.key)], types)
        result.update(jobs)
    return result


def build_attention_jobs(native, output, types):
    result = {}
    for req_id in dict.fromkeys([*output.num_scheduled_tokens, *(output.finished_req_ids or ())]):
        status = native._req_status.get(req_id)
        if status is None:
            continue
        req = status.req
        cap = native._calc_num_offloadable_tokens(status, committed_tokens(req))
        if getattr(native, "_exp515_accepted_token_offload", False):
            cap = min(cap, accepted_prefix_tokens(native, req))
        items, progress = [], []
        for group, state in zip(native.config.kv_group_configs, status.group_states):
            if group.requires_cow_source:
                continue  # Never reconstruct recurrent states from a position.
            limit = cap // group.tokens_per_chunk
            if os.environ.get(EXP515_FLAG, "0") == "1":
                # committed_tokens() has already removed the unprocessed
                # bonus token. A further D-token margin protects every
                # speculative row that the verifier may reject. Keep full
                # page flooring: only pages ending before that mutable tail
                # can reach the CPU tier.
                mutable_tail = max(0, int(getattr(native,
                    "_exp482_num_spec_tokens", 0))) + 1
                limit = max(0, (cap - mutable_tail) // group.tokens_per_chunk)
            else:
                # Legacy EXP482 protection: keep one whole trailing page.
                limit = max(0, limit - 1)
            if getattr(native, "_exp515_accepted_token_offload", False):
                limit = cap // group.tokens_per_chunk
            limit = min(limit, len(state.block_ids), len(state.offload_keys))
            progress.append((state, limit))
            for index in range(state.next_stored_chunk_idx, limit):
                boundary = (index + 1) * group.tokens_per_block
                block = native._exp482_pool.blocks[state.block_ids[index]]
                key = gpu_key(req, group.group_idx, boundary, native.config.tokens_per_hash)
                if key != state.offload_keys[index] or not valid_source(
                        native._exp482_pool, block, key, boundary, recurrent=False):
                    continue
                native._exp482_pool.touch([block])
                items.append((group.group_idx, block, boundary, key))
        if items:
            jobs, advanced = _issue(native, status, items, types)
            result.update(jobs)
        else:
            advanced = True
        if advanced:
            for state, limit in progress:
                # A policy can omit a key (for example, store_threshold).
                # An unpublished/reused source can also fail validation.
                # Retain the first missing key so the next step can retry.
                index = state.next_stored_chunk_idx
                while index < limit:
                    lookup_result = native.manager.lookup(state.offload_keys[index], status.req_context)
                    if lookup_result.name not in {"HIT", "HIT_PENDING"}:
                        break
                    index += 1
                state.next_stored_chunk_idx = max(state.next_stored_chunk_idx, index)
    return result


def complete_job(native, job_id):
    status = native._jobs[job_id]
    if status.pending_count != 0:
        raise RuntimeError("EXP482 native transfer completed before all worker ACKs")
    logger.info("EXP482_OFFLOAD %s", json.dumps({
        "event": "store_complete" if status.is_store else "load_complete",
        "job": job_id, "workers": native.config.num_workers,
        "request_id": status.req_id}, sort_keys=True))
    trace_event("store_complete" if status.is_store else "load_complete",
                job=job_id, keys=[key.hex() for key in sorted(status.keys)],
                request_id=status.req_id, workers=native.config.num_workers)
    pins = native._exp482_pins.pop(job_id, [])
    if pins:
        native._exp482_pool.free_blocks(pins)


def check_reset(native):
    # Stock reset discards job ACKs. Do not release a source while a worker
    # can still read it. The caller must drain transfers before reset.
    if native._jobs or native._exp482_offers or native._exp482_pins:
        raise ValueError("EXP482 native offload reset requires drained transfers")


def _packed_layer_views(tensors_per_block):
    """Return (layer_name, view) for every packed (stride(0) != page) layer."""
    packed = []
    for layer_name, views in tensors_per_block.items():
        for view in views:
            if view.stride(0) != view.shape[1]:
                packed.append((layer_name, view))
    return packed


def _view_slab_key(view):
    """Identity of the real slab a layer view lives in: (storage, block stride,
    num_blocks). Views sharing this key live in the same packed slab and must be
    partitioned against each other; views with different keys live in separate
    allocations and are validated independently."""
    return (view.untyped_storage()._cdata, view.stride(0), view.shape[0])


def validate_packed_partition(packed):
    """Fail closed unless every packed layer's slice is disjoint and in bounds
    WITHIN ITS OWN real slab.

    A mixed INT3 layout can have TWO or more genuinely packed slabs (two
    attention layer groups) plus a separate non-packed GDN allocation. Each real
    slab is identified by (underlying storage, per-block byte stride, num_blocks).
    Disjointness and bounds are checked per slab, so two packed slabs are valid
    (they never share bytes), while a partial overlap within one slab is refused.
    Exact aliases (two layers covering the identical (offset, size) region in one
    slab) are safe and preserved.

    The block-relative offset is ``view.data_ptr() - storage.data_ptr()`` reduced
    modulo the block stride; a normal recurrent view whose base sits in a LATER
    band of a shared allocation has a large absolute offset but a valid
    block-relative slice, so it is not falsely rejected. The slice must fit in
    one block (rel_offset + size <= block_stride) and not overlap a neighbor in
    the same slab.
    """
    if not packed:
        return
    slabs: dict[tuple, list[tuple[str, object]]] = {}
    for layer_name, view in packed:
        slabs.setdefault(_view_slab_key(view), []).append((layer_name, view))
    for slab_key, members in slabs.items():
        block_stride = slab_key[1]
        slices = []
        for layer_name, view in members:
            abs_offset = view.data_ptr() - view.untyped_storage().data_ptr()
            rel_offset = abs_offset % block_stride if block_stride else 0
            size = view.shape[1]
            if rel_offset + size > block_stride:
                raise ValueError(
                    "EXP515 packed layer slice escapes the slab block: "
                    + layer_name)
            slices.append((rel_offset, size, layer_name))
        slices.sort(key=lambda item: (item[0], item[1]))
        for (o1, s1, n1), (o2, s2, n2) in zip(slices, slices[1:]):
            if o1 == o2 and s1 == s2:
                continue  # exact alias: safe (deduplicated per group by the helper)
            if o1 + s1 > o2:
                raise ValueError(
                    "EXP515 packed layer slices overlap (" + str(n1)
                    + " and " + str(n2) + "); refuse mixed-owner copy")


def check_worker_pages(tensors_per_block):
    """Validate cross-layer page layouts for native offload.

    A packed layout interleaves layers per block (stride(0) > page). With
    EXP515_PACKED_NATIVE_OFFLOAD=1, validate that every packed layer's
    (offset, page) slice within the shared slab is disjoint and in bounds, so
    per-group transfer descriptors can copy only that group's bytes. With the
    flag unset, refuse packed layouts (EXP482 behavior) to stay safe.
    """
    packed = _packed_layer_views(tensors_per_block)
    if not packed:
        return
    if os.environ.get(EXP515_FLAG, "0") != "1":
        raise ValueError("EXP482 refuses packed cross-layer native offload pages")
    validate_packed_partition(packed)


def exact_hit(native, status, tokens):
    """Fail to a cache miss if stock mixed-group lookup is not exact.

    A recurrent state cannot be interpolated or rewound within its page.
    Both ends of a whole-page load must align in every selected group.
    """
    start = status.num_locally_computed_tokens
    end = start + tokens
    if any(start % group.tokens_per_chunk or end % group.tokens_per_chunk
           for group in native.config.kv_group_configs):
        return 0
    return tokens


def check_load_boundary(native, request, tokens):
    status = native._req_status[request.request_id]
    if exact_hit(native, status, tokens) != tokens:
        raise ValueError("EXP482 native reload requires an exact all-group boundary")


def record_load(native, job_id, start, boundary, block_ids, group_sizes, block_indices):
    trace_event("load_queued", job=job_id, start=start, boundary=boundary,
                keys=[key.hex() for key in sorted(native._jobs[job_id].keys)],
                request_id=native._jobs[job_id].req_id, block_ids=list(block_ids),
                group_sizes=list(group_sizes), workers=native.config.num_workers)
    logger.info("EXP482_OFFLOAD %s", json.dumps({"event": "load_queued",
        "job": job_id, "start": start, "boundary": boundary,
        "groups": [g.group_idx for g in native.config.kv_group_configs],
        "group_sizes": list(group_sizes), "block_indices": list(block_indices),
        "block_ids": list(block_ids), "workers": native.config.num_workers}, sort_keys=True))


def worker_registered(worker, caches, group_ids):
    parallel = worker.spec.config.parallel
    region = getattr(worker.worker, "_mmap_region", None)
    if region is not None and region.rank != parallel.rank:
        raise ValueError("EXP482 shared native host slot differs from worker rank")
    logger.info("EXP482_OFFLOAD_WORKER %s", json.dumps({"event": "registered",
        "rank": parallel.rank, "world_size": parallel.world_size,
        "host_storage": "shared" if region is not None else "private",
        "host_slot": region.rank if region is not None else None,
        "cpu_chunks": getattr(worker.spec, "num_chunks", None),
        "blocks_per_chunk": getattr(worker.spec, "blocks_per_chunk", None),
        "worker_bytes_per_gpu_block": worker.spec.config.worker_kv_bytes_per_block,
        "cpu_region_bytes": region.total_size_bytes if region is not None else None,
        "groups": list(group_ids),
        "exp515_packed_native": os.environ.get(EXP515_FLAG, "0") == "1",
        "packed_offset_refs": sum(getattr(ref, "offset", 0) > 0
            for refs in caches.group_data_refs for ref in refs),
        "strided_gpu_views": sum(tensor.tensor.stride(0) != tensor.tensor.shape[1]
            for tensor in caches.tensors),
        "nonzero_storage_views": sum(tensor.tensor.storage_offset() != 0
            for tensor in caches.tensors),
        "refs": [[{"tensor": ref.tensor_idx, "bytes": ref.page_size_bytes,
                    "offset": getattr(ref, "offset", 0)}
                  for ref in refs] for refs in caches.group_data_refs],
        "tensor_page_bytes": [tensor.page_size_bytes for tensor in caches.tensors],
        "replicated_layout": worker.spec.replicated_layout,
        "canonical_layout": worker.spec.config.canonical_layout}, sort_keys=True))


def worker_transfer(worker, job_id, operation, event, block_ids=None):
    parallel = worker.spec.config.parallel
    row = {"event": event, "rank": parallel.rank,
           "world_size": parallel.world_size, "job": job_id, "op": operation}
    if block_ids is not None:
        row["block_ids"] = [int(block_id) for block_id in block_ids]
    logger.info("EXP482_OFFLOAD_WORKER %s", json.dumps(row, sort_keys=True))


# Optional EXP502 evidence. This code changes no cache decisions or transfers.
# It runs in the scheduler process and writes one append-only JSON line per event.
def trace_event(event, **fields):
    if os.environ.get("EXP502_OFFLOAD_TRACE", "0") != "1":
        return
    path = os.environ.get("EXP502_OFFLOAD_TRACE_PATH")
    if not path:
        raise ValueError("EXP502_OFFLOAD_TRACE needs EXP502_OFFLOAD_TRACE_PATH")
    row = dict(event=event, monotonic_ns=time.monotonic_ns(), pid=os.getpid(), **fields)
    data = (json.dumps(row, sort_keys=True) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        # One scheduler owns the file. Refuse a short write so evidence is complete.
        if os.write(descriptor, data) != len(data):
            raise OSError("EXP502 trace short write")
    finally:
        os.close(descriptor)


def bind_trace_scheduler(scheduler):
    pool = scheduler.kv_cache_manager.block_pool
    if getattr(pool, "_exp502_trace_bound", False):
        return
    kv = scheduler.kv_cache_config
    config = scheduler.vllm_config
    geometry = []
    for gid, group in enumerate(kv.kv_cache_groups):
        spec = group.kv_cache_spec
        maximum = spec.max_memory_usage_bytes(config)
        page = spec.page_size_bytes
        geometry.append(dict(group=gid, type=type(spec).__name__,
            block_size=spec.block_size, page_bytes=page,
            max_request_bytes=maximum, max_request_pages=(maximum + page - 1) // page,
            host_resident=bool(getattr(group, "host_resident", False))))
    per_request = sum(g["max_request_pages"] for g in geometry if not g["host_resident"])
    trace_event("pool_geometry", physical_pages=kv.num_blocks,
                max_model_len=config.model_config.max_model_len,
                max_request_pages=per_request, groups=geometry,
                logged_tokens_equivalent=int(kv.num_blocks / per_request * config.model_config.max_model_len))
    insert = pool._insert_block_hash
    evict = pool._maybe_evict_cached_block

    def insert_traced(key, block, num_tokens):
        result = insert(key, block, num_tokens)
        if pool.cached_block_hash_to_block.contain(key, block.block_id):
            trace_event("gpu_hash_registered", key=key.hex(), block_id=block.block_id,
                        boundary=num_tokens)
        return result

    def evict_traced(block):
        keys = list(pool.cached_block_hashes_by_block.get(block.block_id, ()))
        if block.block_hash is not None:
            keys.append(block.block_hash)
        boundary = block.block_hash_num_tokens
        result = evict(block)
        if result:
            for key in dict.fromkeys(keys):
                trace_event("gpu_hash_evicted", key=key.hex(), block_id=block.block_id,
                    boundary=boundary,
                    hash_absent=pool.cached_block_hash_to_block.get_one_block(key) is None)
        return result

    pool._insert_block_hash = insert_traced
    pool._maybe_evict_cached_block = evict_traced
    pool._exp502_trace_bound = True
