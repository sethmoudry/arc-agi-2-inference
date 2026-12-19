# SPDX-License-Identifier: Apache-2.0
"""EXP478: read-only snapshots of accepted GDN and SHORT_CONV prefixes.

Stage outside CUDA graphs. Copy after sampling and BEFORE the stock Mamba
postprocess can shift convolution state or overwrite a temporal source slot.
"""
import os
import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.mamba_utils import _copy_mamba_state_block, _TEMPORAL_TILES


def confirm_rank_status(status, *, group=None, dist=None) -> None:
    """Fail every TP rank if checkpoint acknowledgements differ."""
    if group is None:
        from vllm.distributed import get_tp_group
        group = get_tp_group()
    if group.world_size <= 1:
        return
    dist = torch.distributed if dist is None else dist
    minimum = status.clone()
    maximum = status.clone()
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN, group=group.device_group)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group.device_group)
    if not torch.equal(minimum, maximum):
        raise RuntimeError("EXP478 checkpoint status differs across TP ranks")


def share_accepted_counts(accepted, *, group=None, dist=None) -> None:
    """Agree on M, then broadcast the same tensor that stock postprocess uses."""
    if group is None:
        from vllm.distributed import get_tp_group
        group = get_tp_group()
    if group.world_size <= 1:
        return
    dist = torch.distributed if dist is None else dist
    # Do not hide sampler disagreement by overwriting it with rank 0's count.
    confirm_rank_status(accepted, group=group, dist=dist)
    # ranks[0] is the global rank of TP rank 0. PP/DP/PCP/DCP are gated to 1.
    # Broadcast in place so the snapshot, AsyncOutput, and stock postprocess
    # consume this one tensor. The post-copy status fence also covers this op.
    dist.broadcast(accepted, src=group.ranks[0], group=group.device_group)


@triton.jit
def _copy_conv_prefix(
    state_idx, row, bias, tables_ptr, table_stride,
    bases, strides, elem_sizes, inner_sizes, widths, group_indices,
    dim_rows, dim_strides,
    NUM_SPEC: tl.constexpr, DS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Copy only causal convolution history. Zero all speculative tail slots."""
    group = tl.load(group_indices + state_idx).to(tl.int64)
    table = tl.load(tables_ptr + group).to(tl.pointer_type(tl.int32))
    src_id = tl.load(table + row * table_stride).to(tl.int64)
    dst_id = tl.load(table + row * table_stride + NUM_SPEC + 1).to(tl.int64)
    if (src_id <= 0) | (dst_id <= 0) | (src_id == dst_id):
        return
    base = tl.load(bases + state_idx)
    stride = tl.load(strides + state_idx)
    elem = tl.load(elem_sizes + state_idx).to(tl.int64)
    width = tl.load(widths + state_idx).to(tl.int64)
    history = width - NUM_SPEC
    if history <= 0:
        return
    if DS:
        rows = tl.load(dim_rows + state_idx).to(tl.int64)
        row_stride = tl.load(dim_strides + state_idx)
        size = rows * width * elem
    else:
        token_bytes = tl.load(inner_sizes + state_idx) * elem
        size = width * token_bytes
    offsets = tl.arange(0, BLOCK)
    for offset in range(0, tl.cdiv(size, BLOCK)):
        x = offset * BLOCK + offsets
        if DS:
            token = (x // elem) % width
            coord = (x // (width * elem)) * row_stride + token * elem + x % elem
            src_coord = coord + bias.to(tl.int64) * elem
        else:
            token = x // token_bytes
            coord = x
            src_coord = coord + bias.to(tl.int64) * token_bytes
        data = tl.load((base + src_id * stride + src_coord).to(tl.pointer_type(tl.uint8)),
                       mask=(x < size) & (token < history), other=0)
        tl.store((base + dst_id * stride + coord).to(tl.pointer_type(tl.uint8)),
                 data, mask=x < size)


@triton.jit
def snapshot_kernel(
    accepted, starts, boundaries, tables_ptr, table_stride,
    bases, strides, elem_sizes, inner_sizes, widths, group_indices,
    dim_rows, dim_strides,
    NUM_SPEC: tl.constexpr, DS: tl.constexpr, TILES: tl.constexpr,
    status=None, WITH_STATUS: tl.constexpr = False,
):
    row = tl.program_id(0)
    state_idx = tl.program_id(1)
    tile = tl.program_id(2)
    boundary = tl.load(boundaries + row)
    if boundary <= 0:
        return
    start = tl.load(starts + row)
    sampled = tl.load(accepted + row)
    bias = boundary - start - 1
    # This is checkpoint_copy_bias for a full 1 + NUM_SPEC verification
    # window. The last sampled token is the bonus token, not a processed input.
    if (sampled < 1) | (sampled > NUM_SPEC + 1) | (bias < 0) | (bias >= sampled):
        return
    width = tl.load(widths + state_idx)
    if width > 0:
        if tile == 0:
            _copy_conv_prefix(
                state_idx, row, bias, tables_ptr, table_stride,
                bases, strides, elem_sizes, inner_sizes, widths, group_indices,
                dim_rows, dim_strides, NUM_SPEC=NUM_SPEC, DS=DS, BLOCK=1024)
    else:
        _copy_mamba_state_block(
            state_idx, row, 0, NUM_SPEC + 1, bias, tables_ptr, table_stride,
            bases, strides, elem_sizes, inner_sizes, widths, group_indices,
            dim_rows, dim_strides, tile, COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=DS, TEMPORAL_TILES=TILES)
    if WITH_STATUS and state_idx == 0 and tile == 0:
        tl.store(status + row, start.to(tl.int64) * 4294967296 + boundary)


def stage(ctx, output, req_ids, requests, state_indices) -> None:
    """Stage physical source/destination tables. Never extend the live table."""
    plans = getattr(output, "exp478_spec_reply_checkpoints", {})
    ctx._exp478_active = bool(plans)
    if not plans:
        return
    if ctx.recovered_temporal_states:
        raise ValueError("EXP478 does not support RecoverSSM")
    if not set(plans).issubset(req_ids):
        raise ValueError("EXP478 planned request is missing from the worker batch")
    slots = ctx.aligned_state_indices.shape[-1]  # 1 + num_speculative_blocks
    max_reqs = ctx.num_scheduled_tokens_buf.cpu.numel()
    if not hasattr(ctx, "_exp478_buffers"):
        device = ctx.num_scheduled_tokens_buf.gpu.device
        starts = CpuGpuBuffer(max_reqs, dtype=torch.int32, device=device)
        boundaries = CpuGpuBuffer(max_reqs, dtype=torch.int32, device=device)
        tables = [CpuGpuBuffer(max_reqs, slots + 1, dtype=torch.int32, device=device)
                  for _ in ctx.mamba_group_ids]
        pointers = torch.tensor([t.gpu.data_ptr() for t in tables],
                                dtype=torch.int64, device=device)
        ctx._exp478_buffers = starts, boundaries, tables, pointers
    starts, boundaries, tables, _ = ctx._exp478_buffers
    boundaries.np[:len(req_ids)] = 0
    for row, req_id in enumerate(req_ids):
        ticket = plans.get(req_id)
        if ticket is None:
            continue
        _, boundary, start, scheduled, drafts, destinations = ticket
        if (drafts != slots - 1 or scheduled != slots
                or set(destinations) != set(ctx.mamba_group_ids)
                or requests[req_id].num_computed_tokens != start
                or output.num_scheduled_tokens[req_id] != scheduled
                or len(output.scheduled_spec_decode_tokens.get(req_id, ())) != drafts):
            raise ValueError("EXP478 worker and scheduler positions differ")
        starts.np[row] = start
        boundaries.np[row] = boundary
        source_col = state_indices[req_id]
        for table, group in zip(tables, ctx.mamba_group_ids):
            ids = requests[req_id].block_ids[group]
            source_ids = ids[source_col:source_col + slots]
            dest_id = destinations[group]
            if (len(source_ids) != slots or min(source_ids) <= 0
                    or dest_id <= 0 or dest_id in ids):
                raise ValueError("EXP478 snapshot aliases live state or lacks slots")
            table.np[row, :slots] = source_ids
            table.np[row, slots] = dest_id
    starts.copy_to_gpu(len(req_ids))
    boundaries.copy_to_gpu(len(req_ids))
    for table in tables:
        table.copy_to_gpu(len(req_ids))


def stage_checked(ctx, output, req_ids, requests, state_indices) -> None:
    """Make a rank-local MRV1 staging error visible to every TP worker."""
    plans = getattr(output, "exp478_spec_reply_checkpoints", {})
    if not plans:
        # Reset MRV1 step state without adding a collective on idle steps.
        stage(ctx, output, req_ids, requests, state_indices)
        return
    error = None
    try:
        # stage() also clears the active bit when this step has no ticket.
        # Stale plans must not be copied again by a later snapshot call.
        stage(ctx, output, req_ids, requests, state_indices)
    except Exception as exc:
        error = exc
    status = torch.tensor([int(error is not None)], dtype=torch.int32,
                          device=ctx.num_scheduled_tokens_buf.gpu.device)
    confirm_rank_status(status)
    if error is not None:
        raise error


def snapshot(ctx, num_reqs, accepted) -> None:
    if not getattr(ctx, "_exp478_active", False):
        return
    # This is the same accepted-count tensor passed to stock Mamba
    # postprocessing. Confirm it before any rank selects a state slot.
    share_accepted_counts(accepted)
    starts, boundaries, tables, pointers = ctx._exp478_buffers
    slots = ctx.aligned_state_indices.shape[-1]
    status = torch.zeros(num_reqs, dtype=torch.int64, device=accepted.device)
    copy_error = None
    try:
        snapshot_kernel[(num_reqs, ctx.num_states, _TEMPORAL_TILES)](
            accepted, starts.gpu, boundaries.gpu, pointers, tables[0].gpu.stride(0),
            ctx.state_base_addrs, ctx.state_block_strides, ctx.state_elem_sizes,
            ctx.state_inner_sizes, ctx.state_conv_widths, ctx.state_group_indices,
            ctx.state_dim_row_count, ctx.state_dim_row_stride,
            NUM_SPEC=slots - 1, DS=is_conv_state_dim_first(), TILES=_TEMPORAL_TILES,
            status=status, WITH_STATUS=True)
    except Exception as exc:
        copy_error = exc
    copy_error_status = torch.tensor(
        [int(copy_error is not None)], dtype=torch.int32, device=accepted.device)
    confirm_rank_status(copy_error_status)
    if copy_error is not None:
        raise copy_error
    confirm_rank_status(status)


@triton.jit
def prepare_v2_kernel(
    idx_mapping, computed, running_cols, query_starts,
    planned_starts, planned_boundaries, destinations,
    live_tables, compact_tables, boundaries, status,
    live_stride, compact_stride,
    MAX_REQS: tl.constexpr, NUM_REQS: tl.constexpr,
    NUM_GROUPS: tl.constexpr, SLOTS: tl.constexpr, MAMBA_BLOCK: tl.constexpr,
):
    """Gather the V2 source window in batch order. Check GPU positions too."""
    row = tl.program_id(0)
    boundary = tl.load(planned_boundaries + row)
    tl.store(boundaries + row, 0)
    tl.store(status + row, 0)
    if boundary <= 0:
        return
    # A negative status is a hard failure. It stays negative unless every
    # required group and position check succeeds.
    tl.store(status + row, -1)
    slot = tl.load(idx_mapping + row)
    if (slot < 0) | (slot >= MAX_REQS):
        return
    start = tl.load(planned_starts + row)
    actual_start = tl.load(computed + slot)
    col = tl.load(running_cols + slot)
    query_len = tl.load(query_starts + row + 1) - tl.load(query_starts + row)
    if ((actual_start < 0) | (actual_start > start) | (query_len != SLOTS)
            | (col != (actual_start + SLOTS - 1) // MAMBA_BLOCK)
            | (col < 0) | (col + SLOTS > live_stride)
            | (boundary > start + SLOTS)):
        return
    # The CPU position includes unresolved draft inputs. Use the actual GPU
    # start for both state selection and the later FIFO output check.
    tl.store(planned_starts + row, actual_start)
    tl.store(status + row, actual_start.to(tl.int64) * 4294967296)
    if (boundary <= actual_start) | (boundary > actual_start + SLOTS):
        return
    valid = col >= 0
    for group in range(NUM_GROUPS):
        source_table = tl.load(live_tables + group).to(tl.pointer_type(tl.int32))
        target_table = tl.load(compact_tables + group).to(tl.pointer_type(tl.int32))
        dest = tl.load(destinations + group * NUM_REQS + row)
        valid = valid & (dest > 0)
        for j in range(SLOTS):
            source = tl.load(source_table + row * live_stride + col + j)
            valid = valid & (source > 0) & (source != dest)
            tl.store(target_table + row * compact_stride + j, source)
        tl.store(target_table + row * compact_stride + SLOTS, dest)
    if valid:
        tl.store(boundaries + row, boundary)
    else:
        tl.store(status + row, -1)


def stage_v2(model_state, output, batch, block_tables, computed) -> None:
    """Stage a separate copy table after V2 align migration, before forward.

    V2 has no CPU mamba_state_idx map. Its GPU request slots differ from batch
    rows. Use the GPU running column and the gathered batch-order live tables.
    Keep these buffers per step. Async V2 can start another step before the
    previous pinned-memory transfer completes.
    """
    plans = getattr(output, "exp478_spec_reply_checkpoints", {})
    if not plans:
        batch._exp478_plan_active = False
        return
    batch._exp478_plan_active = True
    ctx = model_state._mamba_ctx
    if ctx is None or not ctx.is_initialized or ctx.recovered_temporal_states:
        raise ValueError("EXP478 V2 needs an initialized align copy context")
    if not set(plans).issubset(batch.req_ids):
        raise ValueError("EXP478 planned request is missing from the V2 batch")
    slots = ctx.aligned_state_indices.shape[-1]
    n = batch.num_reqs
    groups = ctx.mamba_group_ids
    device = computed.device
    starts = CpuGpuBuffer(n, dtype=torch.int32, device=device)
    planned = CpuGpuBuffer(n, dtype=torch.int32, device=device)
    destinations = CpuGpuBuffer(len(groups), n, dtype=torch.int32, device=device)
    pointers = CpuGpuBuffer(len(groups), dtype=torch.int64, device=device)
    boundaries = torch.zeros(n, dtype=torch.int32, device=device)
    status = torch.zeros(n, dtype=torch.int64, device=device)
    tables = [torch.empty((n, slots + 1), dtype=torch.int32, device=device)
              for _ in groups]
    used_destinations = set()
    for row, req_id in enumerate(batch.req_ids):
        ticket = plans.get(req_id)
        if ticket is None:
            continue
        _, boundary, start, scheduled, drafts, dests = ticket
        num_draft_tokens = (None if batch.num_draft_tokens_per_req is None
                            else int(batch.num_draft_tokens_per_req[row]))
        query_span = (batch.query_start_loc_np[row + 1]
                      - batch.query_start_loc_np[row])
        computed_tokens = int(batch.num_computed_tokens_np[row])
        no_mtp_batch = (os.environ.get("EXP515_PACKED_NATIVE_OFFLOAD", "0") == "1"
                        and num_draft_tokens is None
                        and drafts == 0 and slots == 1 and scheduled == 1)
        if (drafts != slots - 1 or scheduled != slots
                or set(dests) != set(groups)
                or batch.idx_mapping_np[row] < 0
                or computed_tokens != start
                or batch.num_scheduled_tokens[row] != slots
                or query_span != slots
                or (num_draft_tokens is None and not no_mtp_batch)
                or (num_draft_tokens is not None and num_draft_tokens != drafts)
                or output.num_scheduled_tokens[req_id] != slots
                or len(output.scheduled_spec_decode_tokens.get(req_id, ())) != drafts):
            raise ValueError(
                "EXP478 V2 worker and scheduler metadata differ: "
                f"slots={slots}, drafts={drafts}, scheduled={scheduled}, "
                f"num_draft_tokens_per_req={num_draft_tokens}, "
                f"start={start}, computed={computed_tokens}, "
                f"query_span={query_span}, groups={len(groups)}")
        starts.np[row] = start
        planned.np[row] = boundary
        for g, group in enumerate(groups):
            dest = dests[group]
            if dest <= 0 or dest in used_destinations:
                raise ValueError("EXP478 V2 snapshot destinations must be distinct")
            used_destinations.add(dest)
            destinations.np[g, row] = dest
    for g, table in enumerate(tables):
        if block_tables[groups[g]].stride(0) != ctx.block_table_stride_req:
            raise ValueError("EXP478 V2 live block table stride differs")
        pointers.np[g] = table.data_ptr()
    starts.copy_to_gpu()
    planned.copy_to_gpu()
    destinations.copy_to_gpu()
    pointers.copy_to_gpu()
    prepare_v2_kernel[(n,)](
        batch.idx_mapping, computed, model_state._mamba_state_idx_gpu,
        batch.query_start_loc, starts.gpu, planned.gpu, destinations.gpu,
        ctx.block_table_ptrs, pointers.gpu, boundaries, status,
        ctx.block_table_stride_req, slots + 1,
        MAX_REQS=model_state.max_num_reqs, NUM_REQS=n, NUM_GROUPS=len(groups),
        SLOTS=slots, MAMBA_BLOCK=ctx.block_size)
    batch._exp478_copy_owner = (ctx, starts, planned, destinations, pointers,
                                boundaries, status, tables)


@triton.jit
def stage_accepted_start_kernel(idx_mapping, computed, starts, MAX_REQS: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(idx_mapping + row)
    start = tl.load(computed + slot, mask=(slot >= 0) & (slot < MAX_REQS), other=-1)
    tl.store(starts + row, start)


@triton.jit
def accepted_frontier_kernel(starts, query_starts, drafts, accepted, status):
    row = tl.program_id(0)
    start = tl.load(starts + row)
    span = tl.load(query_starts + row + 1) - tl.load(query_starts + row)
    draft_count = tl.load(drafts + row)
    sampled = tl.load(accepted + row)
    value = tl.full((), -1, tl.int64)
    # Zero-sample prefill cannot publish accepted target state.
    if sampled == 0:
        value = tl.full((), 0, tl.int64)
    elif ((start >= 0) & (span >= draft_count + 1) & (draft_count >= 0)
          & (sampled >= 1) & (sampled <= draft_count + 1)):
        end = start + span - draft_count + sampled - 1
        value = start.to(tl.int64) * 4294967296 + end.to(tl.int64)
    tl.store(status + row, value)


def stage_accepted_v2(model_state, output, batch, computed):
    """Capture the actual target input position for every verification row."""
    batch._exp515_accepted_owner = None
    ctx = model_state._mamba_ctx
    if (os.environ.get("EXP515_PACKED_NATIVE_OFFLOAD", "0") != "1"
            or os.environ.get("EXP515_ACCEPTED_TOKEN_OFFLOAD", "0") != "1"
            or ctx is None or ctx.aligned_state_indices.shape[-1] <= 1):
        return
    n = batch.num_reqs
    drafts = CpuGpuBuffer(n, dtype=torch.int32, device=computed.device)
    for row, req_id in enumerate(batch.req_ids):
        count = len(output.scheduled_spec_decode_tokens.get(req_id, ()))
        metadata = (0 if batch.num_draft_tokens_per_req is None
                    else int(batch.num_draft_tokens_per_req[row]))
        span = int(batch.query_start_loc_np[row + 1] - batch.query_start_loc_np[row])
        if (count != metadata or span != output.num_scheduled_tokens[req_id]
                or span < count + 1):
            raise ValueError("EXP515 accepted-boundary input metadata differs")
        drafts.np[row] = count
    starts = torch.empty(n, dtype=torch.int32, device=computed.device)
    drafts.copy_to_gpu()
    stage_accepted_start_kernel[(n,)](batch.idx_mapping, computed, starts,
                                     MAX_REQS=model_state.max_num_reqs)
    # Per-step buffers survive until the AsyncOutput copy event completes.
    batch._exp515_accepted_owner = (starts, drafts, batch.query_start_loc)


def accepted_status_v2(batch, accepted):
    owner = getattr(batch, "_exp515_accepted_owner", None)
    if owner is None:
        return None
    starts, drafts, query_starts = owner
    status = torch.empty(batch.num_reqs, dtype=torch.int64, device=accepted.device)
    share_accepted_counts(accepted)
    accepted_frontier_kernel[(batch.num_reqs,)](starts, query_starts, drafts.gpu,
                                               accepted, status)
    confirm_rank_status(status)
    return status


def stage_v2_checked(model_state, output, batch, block_tables, computed) -> None:
    """Synchronize rank-local MRV2 metadata errors before the model forward."""
    plans = getattr(output, "exp478_spec_reply_checkpoints", {})
    error = None
    try:
        if (os.environ.get("EXP515_PACKED_NATIVE_OFFLOAD", "0") == "1"
                and os.environ.get("EXP515_ACCEPTED_TOKEN_OFFLOAD", "0") == "1"):
            stage_accepted_v2(model_state, output, batch, computed)
        else:
            batch._exp515_accepted_owner = None
        if plans:
            stage_v2(model_state, output, batch, block_tables, computed)
        else:
            batch._exp478_plan_active = False
    except Exception as exc:
        error = exc
    if plans or getattr(batch, "_exp515_accepted_owner", None) is not None or error is not None:
        status = torch.tensor([int(error is not None)], dtype=torch.int32,
                              device=computed.device)
        confirm_rank_status(status)
    if error is not None:
        raise error


def snapshot_v2(model_state, batch, accepted, output) -> None:
    """Copy before AsyncOutput creates its main-to-copy-stream dependency."""
    accepted_status = (accepted_status_v2(batch, accepted)
        if getattr(batch, "_exp515_accepted_owner", None) is not None else None)
    owner = getattr(batch, "_exp478_copy_owner", None)
    if not getattr(batch, "_exp478_plan_active", False):
        if accepted_status is not None:
            empty = torch.zeros_like(accepted_status)
            output.exp478_spec_reply_checkpoint_status = torch.stack((empty, accepted_status), dim=1)
            output._exp478_copy_owner = (getattr(batch, "_exp515_accepted_owner"), accepted_status)
        return
    # Agree that every worker has the per-step owner before any rank copies.
    owner_status = torch.tensor([int(owner is not None)], dtype=torch.int32,
                                device=accepted.device)
    confirm_rank_status(owner_status)
    if owner is None:
        raise RuntimeError("EXP478 V2 copy owner is missing on a TP rank")
    # Use the exact num_sampled tensor that stock postprocess_sampled consumes.
    share_accepted_counts(accepted)
    ctx, starts, _, _, pointers, boundaries, status, tables = owner
    context_status = torch.tensor(
        [int(ctx is model_state._mamba_ctx)], dtype=torch.int32,
        device=accepted.device)
    confirm_rank_status(context_status)
    if not bool(context_status.item()):
        raise ValueError("EXP478 V2 copy context changed during forward")
    slots = ctx.aligned_state_indices.shape[-1]
    copy_error = None
    try:
        snapshot_kernel[(batch.num_reqs, ctx.num_states, _TEMPORAL_TILES)](
            accepted, starts.gpu, boundaries, pointers.gpu, tables[0].stride(0),
            ctx.state_base_addrs, ctx.state_block_strides, ctx.state_elem_sizes,
            ctx.state_inner_sizes, ctx.state_conv_widths, ctx.state_group_indices,
            ctx.state_dim_row_count, ctx.state_dim_row_stride,
            NUM_SPEC=slots - 1, DS=is_conv_state_dim_first(), TILES=_TEMPORAL_TILES,
            status=status, WITH_STATUS=True)
    except Exception as exc:
        copy_error = exc
    copy_error_status = torch.tensor(
        [int(copy_error is not None)], dtype=torch.int32, device=accepted.device)
    confirm_rank_status(copy_error_status)
    if copy_error is not None:
        raise copy_error
    confirm_rank_status(status)
    # Per-step buffers stay owned until AsyncOutput's copy event completes.
    output._exp478_copy_owner = (owner, getattr(batch, "_exp515_accepted_owner", None), accepted_status)
    output.exp478_spec_reply_checkpoint_status = (status if accepted_status is None
        else torch.stack((status, accepted_status), dim=1))
