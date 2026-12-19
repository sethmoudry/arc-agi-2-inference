"""SGLang pre-KV memory probes. GPU probes are opt-in and require exact shape."""
from __future__ import annotations

import gc
import inspect
import json
import logging
import os
import textwrap
import weakref

log = logging.getLogger(__name__)

PROFILE_TEMP_KV_POOL_TOKENS = 4096
PROFILE_ALIAS_PAGE_START = 32
PROFILE_ALIAS_PAGE_TOKENS = 32
PROFILE_CHUNK_LOCATIONS_START = 64
PROFILE_GRAPH_RECEIPT_SCHEMA = dict(
    graphs=[24, 32],
    max_running_requests=32,
    mamba_slots=64,
    dcp_size=2,
    target_model='INT3 B',
    draft_model='sethmoudry/qwen3-8-flash-next-mtp-int4',
)
PROFILE_POST_GRAPH_MARGIN_BYTES = int(0.15 * (1 << 30))
PROFILE_MIN_POST_GRAPH_FREE_BYTES = int(0.65 * (1 << 30))


def _move_mm_tensors_to_device(value, device, torch):
    """Move tensor leaves in native multimodal metadata to the profile device."""
    if torch.is_tensor(value):
        return value.to(device=device, non_blocking=False)
    if isinstance(value, dict):
        for key, child in tuple(value.items()):
            value[key] = _move_mm_tensors_to_device(child, device, torch)
        return value
    if isinstance(value, list):
        for index, child in enumerate(value):
            value[index] = _move_mm_tensors_to_device(child, device, torch)
        return value
    if isinstance(value, tuple):
        return tuple(_move_mm_tensors_to_device(child, device, torch) for child in value)
    return value


def _move_native_mm_inputs_to_device(mm_inputs, device, torch):
    defer_qwen4_raw_features = (
        os.environ.get("SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE") == "1"
    )
    for name in ('mm_items', 'mrope_positions', 'mrope_position_delta',
                 'mrope_position_delta_repeated_cache', 'vision_position_ids',
                 'visible_frame_counts'):
        if hasattr(mm_inputs, name):
            setattr(mm_inputs, name,
                    _move_mm_tensors_to_device(getattr(mm_inputs, name), device, torch))
    for item in mm_inputs.mm_items:
        for name in ('feature', 'precomputed_embeddings', 'model_specific_data'):
            if name == 'feature' and defer_qwen4_raw_features:
                continue
            if hasattr(item, name):
                setattr(item, name,
                        _move_mm_tensors_to_device(getattr(item, name), device, torch))
    return mm_inputs


def load_graph_capture_receipt(path):
    """Load graph bytes and an optional measured startup headroom correction."""
    with open(path) as source:
        receipt = json.load(source)
    for key, expected in PROFILE_GRAPH_RECEIPT_SCHEMA.items():
        if receipt.get(key) != expected:
            raise RuntimeError(f'graph receipt {key} mismatch: {receipt.get(key)!r}')
    if receipt.get('rank') != 0:
        raise RuntimeError('graph receipt must contain the rank-zero upper bound')
    graph_bytes = receipt.get('graph_delta_upper_bound_bytes')
    if not isinstance(graph_bytes, int) or graph_bytes <= 0:
        raise RuntimeError('graph receipt has no positive byte upper bound')
    correction_bytes = receipt.get('startup_headroom_correction_bytes', 0)
    if type(correction_bytes) is not int or correction_bytes < 0:
        raise RuntimeError('graph receipt startup headroom correction must be a nonnegative integer')
    return graph_bytes, correction_bytes


def load_graph_capture_bytes(path):
    """Load the prior same-shape graph receipt; fail closed on a mismatch."""
    return load_graph_capture_receipt(path)[0]


def required_reserve_bytes(measured_profile_peak_bytes, graph_capture_bytes,
                           margin_bytes, native_slack_bytes,
                           native_mm_reservation_bytes):
    """Reserve the full probe peak plus graphs/margin beyond native holds."""
    needed = (int(measured_profile_peak_bytes) + int(graph_capture_bytes)
              + int(margin_bytes) - int(native_slack_bytes)
              - int(native_mm_reservation_bytes))
    return max(0, needed)


def encoder_peak_upper_bound_bytes(profile_window_peak_bytes,
                                   pre_encoder_allocated_bytes):
    """Bound encoder activation by the global peak after it starts."""
    return max(0, int(profile_window_peak_bytes)
               - int(pre_encoder_allocated_bytes))


def post_graph_target_bytes(transient_peak_bytes, margin_bytes=PROFILE_POST_GRAPH_MARGIN_BYTES,
                            minimum_free_bytes=PROFILE_MIN_POST_GRAPH_FREE_BYTES):
    """Keep at least the free-memory floor or transient peak plus margin."""
    return max(int(minimum_free_bytes), int(transient_peak_bytes) + int(margin_bytes))


def native_kv_reservations_bytes(model_runner):
    """Return the same slack and multimodal reservation used by KV sizing."""
    from sglang.srt.mem_cache.kv_cache_configurator import mm_runtime_reservation_gb
    from sglang.srt.runtime_context import get_mm, get_schedule

    pre_model_load_memory = getattr(model_runner, 'pre_model_load_memory', None)
    if pre_model_load_memory is None:
        raise RuntimeError('native pre-model memory is unavailable for reserve accounting')
    schedule = get_schedule()
    mm = get_mm()
    slack_bytes = int(float(pre_model_load_memory)
                      * (1.0 - float(schedule.mem_fraction_static)) * (1 << 30))
    mm_gib = mm_runtime_reservation_gb(
        is_multimodal=bool(model_runner.model_config.is_multimodal),
        mm_feature_transport=mm.mm_feature_transport,
    )
    return slack_bytes, int(float(mm_gib) * (1 << 30))


def log_memory_snapshot(phase):
    """Log per-rank GPU allocator and driver-free bytes for graph capture."""
    import torch

    device = torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    row = dict(phase=str(phase), rank=int(rank),
               allocated_bytes=int(torch.cuda.memory_allocated(device)),
               reserved_bytes=int(torch.cuda.memory_reserved(device)),
               free_bytes=int(free_bytes), total_bytes=int(total_bytes))
    log.warning('SGLANG_MEMORY_SNAPSHOT %s', json.dumps(row, sort_keys=True))
    return row


def profile_shape(batch_size=32, chunk_tokens=2048, context_tokens=131072):
    """Return the fixed single-forward profile shape or fail closed."""
    shape = dict(batch_size=batch_size, chunk_tokens=chunk_tokens,
                 context_tokens=context_tokens)
    if shape != dict(batch_size=32, chunk_tokens=2048, context_tokens=131072):
        raise RuntimeError(f'unsupported measured-peak profile shape: {shape}')
    if chunk_tokens % batch_size:
        raise RuntimeError('profile chunk must divide evenly across requests')
    return dict(**shape, buffer_tokens_per_request=chunk_tokens // batch_size)


def profile_chunk_lengths(shape):
    """Return a long first request and one-token peers for the profile batch."""
    lengths = [shape['chunk_tokens'] - shape['batch_size'] + 1]
    lengths.extend([1] * (shape['batch_size'] - 1))
    if sum(lengths) != shape['chunk_tokens'] or min(lengths) < 1:
        raise RuntimeError('profile request chunks do not sum to the token budget')
    return lengths


def profile_prefix_lengths(shape):
    return [shape['context_tokens'] - length for length in profile_chunk_lengths(shape)]


def profile_cache_layout(shape):
    """Validate disjoint prefix and output locations in the temporary pool."""
    alias_start = PROFILE_ALIAS_PAGE_START
    alias_end = alias_start + PROFILE_ALIAS_PAGE_TOKENS
    output_start = PROFILE_CHUNK_LOCATIONS_START
    output_end = output_start + shape['chunk_tokens']
    if alias_start < 0 or output_start < alias_end:
        raise RuntimeError('synthetic prefix page overlaps output locations')
    if output_end > PROFILE_TEMP_KV_POOL_TOKENS:
        raise RuntimeError('profile output locations exceed temporary KV pool')
    return dict(alias_page_start=alias_start,
                alias_page_tokens=PROFILE_ALIAS_PAGE_TOKENS,
                output_start=output_start,
                output_end=output_end,
                temporary_pool_tokens=PROFILE_TEMP_KV_POOL_TOKENS)


def _prefill_dummy_source(base_module):
    """Return the pinned dummy method with explicit prefix-length metadata."""
    source = textwrap.dedent(inspect.getsource(base_module.BaseRunner._dummy_run))
    source = source.replace(
        'extend_num_tokens_per_req: Optional[int] = None,',
        'extend_num_tokens_per_req: Optional[int] = None,\n'
        '        extend_prefix_len: int = 0,\n'
        '        extend_seq_lens_override=None,\n'
        '        extend_prefix_lens_override=None,\n'
        '        input_ids_override=None,\n'
        '        mm_inputs=None,',
    )
    old = 'if mr.spec_algorithm.is_speculative() and not _is_pd_prefill_target:'
    new = ('if mr.spec_algorithm.is_speculative() and not _is_pd_prefill_target '
           'and forward_mode_override != ForwardMode.EXTEND:')
    assert source.count(old) == 1
    source = source.replace(old, new)
    old = 'input_ids = buffers.input_ids[:num_tokens]'
    new = ('input_ids = buffers.input_ids[:num_tokens]\n'
           '    if input_ids_override is not None:\n'
           '        if input_ids_override.numel() != num_tokens:\n'
           '            raise ValueError("input ID override must match the token count")\n'
           '        input_ids.copy_(input_ids_override.reshape(-1))')
    assert source.count(old) == 1
    source = source.replace(old, new)
    old = 'forward_batch = mr.prepare_dummy_forward_batch(forward_batch)'
    new = ('if mm_inputs is not None:\n'
           '        if len(mm_inputs) != batch_size:\n'
           '            raise ValueError("multimodal inputs must match the batch size")\n'
           '        forward_batch.mm_inputs = mm_inputs\n'
           '    forward_batch = mr.prepare_dummy_forward_batch(forward_batch)')
    assert source.count(old) == 1
    source = source.replace(old, new)
    old = 'not mr.spec_algorithm.is_speculative() or _is_pd_prefill_target'
    new = ('not mr.spec_algorithm.is_speculative() or _is_pd_prefill_target '
           'or forward_mode_override == ForwardMode.EXTEND')
    assert source.count(old) == 1
    source = source.replace(old, new)
    old = 'spec_info = create_dummy_verify_input('
    new = 'spec_info = None if capture_forward_mode == ForwardMode.EXTEND else create_dummy_verify_input('
    assert source.count(old) == 1
    source = source.replace(old, new)
    # Eagle MTP captures every target-prefill hidden state before its draft
    # extend. The measured prefill must use the same mode, even though this
    # synthetic forward has no verify metadata.
    old = 'if capture_hidden_mode != CaptureHiddenMode.FULL:'
    new = ('if (capture_forward_mode == ForwardMode.EXTEND and '
           'mr.spec_algorithm.is_speculative() and not mr.is_draft_worker):\n'
           '        capture_hidden_mode = CaptureHiddenMode.FULL\n'
           '    if capture_hidden_mode != CaptureHiddenMode.FULL:')
    assert source.count(old) == 1
    source = source.replace(old, new)
    # A genuine EXTEND must set the process-global mode used by MoE routing.
    old = 'set_is_extend_in_batch(False)'
    assert source.count(old) == 1
    source = source.replace(old, 'set_is_extend_in_batch(capture_forward_mode == ForwardMode.EXTEND)')
    replacements = (
        ('seq_lens.fill_(per_req_extend_len)',
         'seq_lens.fill_(extend_prefix_len + per_req_extend_len)'),
        ('seq_lens_cpu.fill_(per_req_extend_len)',
         'seq_lens_cpu.fill_(extend_prefix_len + per_req_extend_len)'),
        ('extend_prefix_lens_cpu = [0] * batch_size',
         'extend_prefix_lens_cpu = [extend_prefix_len] * batch_size'),
        ('extend_seq_lens_cpu = [per_req_extend_len] * batch_size',
         'extend_seq_lens_cpu = [per_req_extend_len] * batch_size\n'
         '        if (extend_seq_lens_override is None) != (extend_prefix_lens_override is None):\n'
         '            raise ValueError("extend length and prefix overrides must be paired")\n'
         '        if extend_seq_lens_override is not None:\n'
         '            extend_seq_lens_cpu = list(extend_seq_lens_override)\n'
         '            extend_prefix_lens_cpu = list(extend_prefix_lens_override)\n'
         '            if len(extend_seq_lens_cpu) != batch_size or len(extend_prefix_lens_cpu) != batch_size:\n'
         '                raise ValueError("extend metadata must match batch size")\n'
         '            if sum(extend_seq_lens_cpu) != num_tokens or any(length <= 0 for length in extend_seq_lens_cpu):\n'
         '                raise ValueError("extend lengths must cover the input token count")\n'
         '            if any(prefix < 0 for prefix in extend_prefix_lens_cpu):\n'
         '                raise ValueError("prefix lengths must be non-negative")\n'
         '            total_seq_lens = [prefix + length for prefix, length in zip(extend_prefix_lens_cpu, extend_seq_lens_cpu)]\n'
         '            seq_lens.copy_(torch.tensor(total_seq_lens, dtype=torch.int32, device=mr.device))\n'
         '            seq_lens_cpu.copy_(torch.tensor(total_seq_lens, dtype=torch.int32))'),
        ('extend_seq_lens = torch.full(\n'
         '            (batch_size,), per_req_extend_len, dtype=torch.int32, device=mr.device\n'
         '        )',
         'extend_seq_lens = torch.tensor(\n'
         '            extend_seq_lens_cpu, dtype=torch.int32, device=mr.device\n'
         '        )'),
        ('extend_prefix_lens = torch.zeros(\n'
         '            (batch_size,), dtype=torch.int32, device=mr.device\n'
         '        )',
         'extend_prefix_lens = torch.tensor(\n'
         '            extend_prefix_lens_cpu, dtype=torch.int32, device=mr.device\n'
         '        )'),
        ('extend_start_loc = torch.arange(\n'
         '            0, num_tokens, num_tokens_per_req, dtype=torch.int32, device=mr.device\n'
         '        )',
         'extend_start_loc = torch.zeros((batch_size,), dtype=torch.int32, device=mr.device)\n'
         '        extend_start_loc[1:] = torch.cumsum(extend_seq_lens[:-1], dim=0)'),
    )
    for old, new in replacements:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


def _prefill_dummy_method(base_module):
    namespace = dict(base_module.__dict__)
    source = _prefill_dummy_source(base_module)
    exec(compile(source, '<sglang-prefill-dummy>', 'exec'), namespace)
    return namespace['_dummy_run']


def _max_context_scorer(mr):
    import torch
    from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
    from sglang.srt.layers.attention.qsa.dcp_indexer import gather_candidates
    from sglang.srt.layers.attention.qsa.dcp_indexer_kernels import packed_indexer_scores
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    profile = parse_qsa_profile(mr.model_config.hf_text_config)
    assert parallel.attn_dcp_size == 2 and profile.head_dim == 128
    assert profile.compress_ratio == 4
    rows, context, batch = 2048, 131072, 32
    assert rows % batch == 0
    device = mr.device
    # Page 1 maps to physical compressed rows 8..15 on each DCP rank.
    pages = torch.ones((batch, context // 64), dtype=torch.int32, device=device)
    cache = torch.zeros((16, 1, 128), dtype=mr.dtype, device=device)
    q = torch.zeros((rows, 4, 128), dtype=mr.dtype, device=device)
    row_to_batch = torch.arange(rows, dtype=torch.int32, device=device) // (rows // batch)
    lengths = torch.full((rows,), context, dtype=torch.int32, device=device)
    positions = lengths - 1
    topk = profile.budget // profile.compress_ratio
    packed = packed_indexer_scores(q, cache, pages, row_to_batch, positions,
                                   lengths, parallel.attn_dcp_rank, heads=4, topk=topk)
    local = torch.topk(packed, topk, dim=1, sorted=True).values
    gathered = gather_candidates(parallel.dcp_group, local, topk=topk)
    torch.cuda.synchronize(device)
    assert gathered.shape == (rows, topk)


def measure_full_context_peak(scheduler):
    """Measure one full-context target EXTEND forward before final KV sizing.

    The first request gets a native seven-image 2017-token chunk. The other 31
    requests get one token each. Each logical prefix maps repeatedly to one
    physical 32-token page. Output tokens use unique locations in a bounded
    temporary pool. This measures allocation behavior, not model quality or
    realistic KV data.
    """
    import torch
    import sglang.srt.model_executor.runner.base_runner as base
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer, set_global_indexer_capturer
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer, set_global_experts_capturer

    shape = profile_shape()
    batch = shape['batch_size']
    chunk = shape['chunk_tokens']
    context = shape['context_tokens']
    buffer_tokens_per_request = shape['buffer_tokens_per_request']
    chunk_lengths = profile_chunk_lengths(shape)
    prefix_lengths = profile_prefix_lengths(shape)
    layout = profile_cache_layout(shape)
    mr = scheduler.tp_worker.model_runner
    if mr.device != 'cuda' or mr.is_draft_worker or get_parallel().attn_dcp_size != 2:
        raise RuntimeError('measured peak requires CUDA target worker and DCP=2')
    args = mr.server_args
    configured = (getattr(args, 'max_running_requests', None),
                  getattr(args, 'chunked_prefill_size', None),
                  getattr(args, 'context_length', None))
    expected = (batch, chunk, context)
    if configured != expected:
        raise RuntimeError(f'measured peak requires batch/chunk/context={expected}; got {configured}')
    if mr.memory_pool_config is not None or mr.req_to_token_pool is not None:
        raise RuntimeError('measured peak requires target with no existing KV pool')
    if get_parallel().config.dcp_replicate_q_proj:
        raise RuntimeError('measured peak cannot rebuild replicated Q projections')
    if mr.enable_hisparse:
        raise RuntimeError('measured peak cannot rebuild HiSparse')
    fixture_path = os.environ.get('SGLANG_PRE_KV_MM_FIXTURE')
    graph_receipt_path = os.environ.get('SGLANG_PRE_KV_GRAPH_RECEIPT')
    if not fixture_path or not graph_receipt_path:
        raise RuntimeError('measured peak requires native MM fixture and graph receipt paths')
    graph_capture_bytes, startup_headroom_correction_bytes = load_graph_capture_receipt(
        graph_receipt_path)
    native_slack_bytes, native_mm_reservation_bytes = native_kv_reservations_bytes(mr)

    old_resolve = KVCacheConfigurator._resolve_memory_pool_config
    old_indexer = get_global_indexer_capturer()
    old_experts = get_global_experts_capturer()
    helper = buffers = pool = table = ids = chunk_locs = positions = run = None
    fixture = input_ids_override = mm_inputs = profile_mm_positions = None
    result = None
    allocated = False
    refs = {}
    backend_persistent_bytes = 0
    transient_peak_bytes = 0
    profile_resident_delta_bytes = 0
    retained_after_teardown_bytes = 0
    clear_mm_cache = None
    mm_schedule = None
    old_mm_embedding_cache = None
    pre_temporary_pool_allocated = None
    visual_pre_hook = visual_post_hook = None
    encoder_peak_bytes = 0
    encoder_call_count = 0
    encoder_start_allocations = []
    try:
        torch.cuda.synchronize(mr.device)
        pre_temporary_pool_allocated = int(torch.cuda.memory_allocated(mr.device))
        KVCacheConfigurator._resolve_memory_pool_config = lambda self, _: MemoryPoolConfig(
            max_total_num_tokens=PROFILE_TEMP_KV_POOL_TOKENS,
            max_running_requests=batch)
        allocated = True
        scheduler.tp_worker.alloc_memory_pool()
        KVCacheConfigurator._resolve_memory_pool_config = old_resolve
        pool = mr.req_to_token_pool
        if pool.size < batch or pool.req_to_token.shape[1] < context:
            raise RuntimeError('temporary request table cannot represent the full context')
        if pool.mamba_pool.size < batch:
            raise RuntimeError('temporary Mamba pool cannot represent profile batch')
        refs = {name: weakref.ref(getattr(mr, name)) for name in
                ('req_to_token_pool', 'token_to_kv_pool', 'token_to_kv_pool_allocator')}
        torch.cuda.synchronize(mr.device)
        baseline = torch.cuda.memory_allocated(mr.device)
        torch.cuda.reset_peak_memory_stats(mr.device)
        # _alloc_dummy_decode_buffers reads mr.attn_backend. Keep backend
        # initialization inside the peak window, before building those buffers.
        mr.init_attention_backends()
        backend_ready = torch.cuda.memory_allocated(mr.device)
        backend_persistent_bytes = max(0, int(backend_ready) - int(baseline))
        from sglang_int3.profile_multimodal import (
            clear_profile_multimodal_cache,
            load_profile_multimodal,
        )
        import sglang.srt.managers.mm_schedule as mm_schedule
        from sglang.srt.environ import envs

        clear_mm_cache = clear_profile_multimodal_cache
        # Temporary pool construction can bypass kv_cache_builder, which is
        # where production normally initializes this cache. Install a fresh
        # instance with the production size before running the native MM path.
        old_mm_embedding_cache = mm_schedule.embedding_cache
        mm_schedule.init_mm_embedding_cache(
            envs.SGLANG_VLM_CACHE_SIZE_MB.get() * 1024 * 1024
        )
        profile_mm_cache = mm_schedule.embedding_cache
        fixture = load_profile_multimodal(
            fixture_path, prefix_offset=prefix_lengths[0],
            chunk_tokens=chunk_lengths[0])
        mm_receipt = fixture['receipt']
        if mm_receipt.get('image_count') != 7:
            raise RuntimeError('measured peak MM fixture must contain seven images')
        fixture_ids = fixture['input_ids']
        if fixture_ids.numel() != chunk_lengths[0]:
            raise RuntimeError('MM fixture input IDs do not match the active long chunk')
        input_ids_override = torch.zeros(chunk, dtype=torch.int64, device=mr.device)
        input_ids_override[:chunk_lengths[0]].copy_(
            fixture_ids.to(device=mr.device, dtype=torch.int64))
        mm_inputs = _move_native_mm_inputs_to_device(fixture['mm_inputs'], mr.device, torch)
        profile_mm_positions = mm_inputs.mrope_positions
        if profile_mm_positions is not None:
            if tuple(profile_mm_positions.shape) != (3, chunk_lengths[0]):
                raise RuntimeError('MM fixture mrope positions do not match the long chunk')
        ids = torch.arange(1, batch + 1, device=mr.device, dtype=torch.int64)
        # Each logical 32-token prefix page aliases the same physical page.
        alias_page_tokens = layout['alias_page_tokens']
        alias_page_start = layout['alias_page_start']
        chunk_locs = torch.arange(layout['output_start'], layout['output_end'],
                                  device=mr.device, dtype=torch.int64)
        table = pool.req_to_token
        chunk_start = 0
        for row, (chunk_len, prefix_len) in enumerate(
                zip(chunk_lengths, prefix_lengths), start=1):
            alias_locs = (torch.arange(prefix_len, device=mr.device, dtype=torch.int64)
                          % alias_page_tokens) + alias_page_start
            table[row, :prefix_len] = alias_locs.to(torch.int32)
            chunk_end = chunk_start + chunk_len
            table[row, prefix_len:context] = chunk_locs[chunk_start:chunk_end].to(torch.int32)
            chunk_start = chunk_end
        pool.req_index_to_mamba_index_mapping[ids] = ids.to(torch.int32)

        class ProbeRunner(base.BaseRunner):
            can_run_graph = lambda *a, **k: False
            load_batch = lambda *a, **k: None
            execute = lambda *a, **k: None

        helper = ProbeRunner(mr)
        buffers = helper._alloc_dummy_decode_buffers(
            batch, num_tokens_per_req=buffer_tokens_per_request,
            allocate_logits_buffer=False)
        buffers.req_pool_indices.copy_(ids)
        buffers.out_cache_loc.copy_(chunk_locs)
        positions = torch.cat([
            torch.arange(prefix_len, context, device=mr.device, dtype=torch.int64)
            for prefix_len in prefix_lengths
        ])
        buffers.positions.copy_(positions)
        buffers.mrope_positions.copy_(positions.expand(3, -1))
        if profile_mm_positions is not None:
            buffers.mrope_positions[:, :chunk_lengths[0]].copy_(profile_mm_positions)
        run = _prefill_dummy_method(base)

        visual = getattr(mr.model, 'visual', None)
        if visual is None:
            raise RuntimeError('measured MM profile cannot find the model visual encoder')

        def record_encoder_start(_module, _inputs):
            encoder_start_allocations.append(
                int(torch.cuda.memory_allocated(mr.device)))

        def record_encoder_end(_module, _inputs, _output):
            nonlocal encoder_peak_bytes, encoder_call_count
            if not encoder_start_allocations:
                raise RuntimeError('visual encoder hook received no matching start')
            start_allocated = encoder_start_allocations.pop()
            encoder_window_peak = int(torch.cuda.max_memory_allocated(mr.device))
            encoder_peak_bytes = max(
                encoder_peak_bytes,
                encoder_peak_upper_bound_bytes(encoder_window_peak, start_allocated))
            encoder_call_count += 1

        visual_pre_hook = visual.register_forward_pre_hook(record_encoder_start)
        visual_post_hook = visual.register_forward_hook(record_encoder_end)

        # Include profile buffers, backend setup, and the one full-context
        # forward in one peak window. Backends are destroyed below, so their
        # allocations belong in the reserve too.
        with torch.inference_mode():
            run(helper, batch_size=batch, buffers=buffers,
                forward_mode_override=ForwardMode.EXTEND,
                extend_num_tokens_per_req=buffer_tokens_per_request,
                extend_seq_lens_override=chunk_lengths,
                extend_prefix_lens_override=prefix_lengths,
                input_ids_override=input_ids_override,
                mm_inputs=[mm_inputs] + [None] * (batch - 1))
        torch.cuda.synchronize(mr.device)
        peak = int(torch.cuda.max_memory_allocated(mr.device) - baseline)
        if peak <= 0:
            raise RuntimeError('measured full-context forward reported no allocator peak')
        if encoder_call_count <= 0 or encoder_start_allocations:
            raise RuntimeError('native seven-image profile did not complete a visual encoder call')
        post_forward_allocated = int(torch.cuda.memory_allocated(mr.device))
        # The final pool profiler sees any allocations left live after this
        # function. Release the fixture and profile buffers before measuring
        # that resident delta, so the reserve does not count them twice.
        if clear_mm_cache is not None:
            clear_mm_cache()
        fixture = input_ids_override = mm_inputs = profile_mm_positions = None
        helper = buffers = table = ids = chunk_locs = positions = run = None
        alias_locs = None
        gc.collect()
        torch.cuda.synchronize(mr.device)
        profile_resident_delta_bytes = max(
            0, int(torch.cuda.memory_allocated(mr.device)) - int(baseline))
        transient_peak_bytes = max(0, peak - profile_resident_delta_bytes)
        # Probe backends are torn down in finally and rebuilt after KV sizing,
        # so their persistent allocation must remain in the held reserve.
        result = dict(measured_peak_bytes=peak,
                      backend_persistent_bytes=backend_persistent_bytes,
                      post_forward_allocated_bytes=post_forward_allocated,
                      profile_resident_delta_bytes=profile_resident_delta_bytes,
                      transient_peak_bytes=transient_peak_bytes,
                      graph_capture_bytes=graph_capture_bytes,
                      startup_headroom_correction_bytes=startup_headroom_correction_bytes,
                      post_graph_margin_bytes=PROFILE_POST_GRAPH_MARGIN_BYTES,
                      native_slack_bytes=native_slack_bytes,
                      native_mm_reservation_bytes=native_mm_reservation_bytes,
                      retained_after_teardown_bytes=0,
                      effective_peak_bytes=peak,
                      per_rank_required_reserve_bytes=0,
                      multimodal_embedding_cache_limit_bytes=int(profile_mm_cache.max_size),
                      encoder_peak_bytes=encoder_peak_bytes,
                      encoder_peak_kind='upper bound from overall profile-window allocator peak above pre-encoder allocation',
                      encoder_call_count=encoder_call_count,
                      multimodal_fixture=mm_receipt,
                      profile_batch_size=batch,
                      profile_chunk_tokens=chunk,
                      profile_context_tokens=context,
                      profile_buffer_tokens_per_request=buffer_tokens_per_request,
                      profile_max_chunk_tokens=max(chunk_lengths),
                      profile_min_chunk_tokens=min(chunk_lengths),
                      profile_chunk_lengths=chunk_lengths,
                      profile_prefix_lengths=prefix_lengths,
                      profile_capture_hidden_mode='FULL',
                      synthetic_prefix_cache=True,
                      aliased_prefix_page_tokens=alias_page_tokens,
                      aliased_prefix_page_start=alias_page_start,
                      temporary_kv_pool_tokens=layout['temporary_pool_tokens'],
                      measurement='one target full-context EXTEND forward with native seven-image MM path; PyTorch allocator peak above pre-profile baseline',
                      coverage='target weights resident; full logical context; native multimodal features and IDs, profile buffers, backend init, and forward in one peak window; no CUDA graph capture')
    finally:
        KVCacheConfigurator._resolve_memory_pool_config = old_resolve
        base.set_is_extend_in_batch(False)
        if visual_pre_hook is not None:
            visual_pre_hook.remove()
        if visual_post_hook is not None:
            visual_post_hook.remove()
        helper = buffers = table = ids = chunk_locs = positions = run = None
        fixture = input_ids_override = mm_inputs = profile_mm_positions = None
        if clear_mm_cache is not None:
            clear_mm_cache()
        if mm_schedule is not None:
            # Do not leave the temporary cache installed. The normal pool
            # builder installs the production cache after KV sizing.
            mm_schedule.embedding_cache = old_mm_embedding_cache
        if allocated:
            set_global_indexer_capturer(old_indexer)
            set_global_experts_capturer(old_experts)
            for name in ('memory_pool_config', 'req_to_token_pool', 'token_to_kv_pool',
                         'token_to_kv_pool_allocator', 'kv_cache_configurator',
                         '_unified_memory_pool', 'attn_backend', 'decode_attn_backend',
                         'decode_attn_backend_group', 'ngram_embedding_manager',
                         'canary_manager', 'graph_shared_output'):
                setattr(mr, name, None)
            pool = None
            gc.collect()
            torch.cuda.synchronize(mr.device)
            torch.cuda.empty_cache()
            after_teardown_allocated = int(torch.cuda.memory_allocated(mr.device))
            if pre_temporary_pool_allocated is not None:
                retained_after_teardown_bytes = max(
                    0, after_teardown_allocated - pre_temporary_pool_allocated)
            leaked = [name for name, ref in refs.items() if ref() is not None]
            if leaked:
                raise RuntimeError(f'SGLANG temporary pool teardown retained references: {leaked}')
        if result is not None:
            effective_peak_bytes = max(0, int(result['measured_peak_bytes'])
                                       - retained_after_teardown_bytes)
            target_free_bytes = post_graph_target_bytes(result['transient_peak_bytes'])
            effective_margin_bytes = target_free_bytes - int(result['transient_peak_bytes'])
            result['retained_after_teardown_bytes'] = retained_after_teardown_bytes
            result['effective_peak_bytes'] = effective_peak_bytes
            result['post_graph_target_bytes'] = target_free_bytes
            result['post_graph_margin_bytes'] = effective_margin_bytes
            result['per_rank_required_reserve_bytes'] = required_reserve_bytes(
                effective_peak_bytes, result['graph_capture_bytes'],
                effective_margin_bytes, result['native_slack_bytes'],
                result['native_mm_reservation_bytes']) + startup_headroom_correction_bytes
            log.warning('SGLANG_PRE_KV_MEASURED_PEAK %s',
                        json.dumps(result, sort_keys=True))
    return result


def measure(scheduler):
    """Run only when caller accepts the prototype's stated coverage limits.

    Returns per-rank PyTorch allocated-memory peaks above each probe baseline.
    The caller must use a distributed maximum across ranks when sizing. The
    peaks do not include allocations made outside PyTorch's CUDA allocator.
    """
    import torch
    import sglang.srt.model_executor.runner.base_runner as base
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer, set_global_indexer_capturer
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer, set_global_experts_capturer

    mr = scheduler.tp_worker.model_runner
    if mr.device != 'cuda' or mr.is_draft_worker or get_parallel().attn_dcp_size != 2:
        raise RuntimeError('SGLANG prototype requires CUDA target and DCP=2')
    if mr.memory_pool_config is not None or mr.req_to_token_pool is not None:
        raise RuntimeError('SGLANG prototype requires target with no existing pool')
    if get_parallel().config.dcp_replicate_q_proj:
        raise RuntimeError('SGLANG prototype cannot rebuild replicated Q projections')
    if mr.enable_hisparse:
        raise RuntimeError('SGLANG prototype cannot rebuild HiSparse')
    old_resolve = KVCacheConfigurator._resolve_memory_pool_config
    before = None
    helper = buffers = pool = None
    allocated = False
    old_indexer = get_global_indexer_capturer()
    old_experts = get_global_experts_capturer()
    refs = {}
    try:
        # Target-only temporary pool. Draft weights already exist and remain resident.
        KVCacheConfigurator._resolve_memory_pool_config = lambda self, _: MemoryPoolConfig(
            max_total_num_tokens=4096, max_running_requests=32)
        scheduler.tp_worker.alloc_memory_pool()
        allocated = True
        KVCacheConfigurator._resolve_memory_pool_config = old_resolve
        before_backend = torch.cuda.memory_allocated(mr.device)
        mr.init_attention_backends()
        torch.cuda.synchronize(mr.device)
        backend_persistent = max(0, torch.cuda.memory_allocated(mr.device) - before_backend)
        pool = mr.req_to_token_pool
        refs = {name: weakref.ref(getattr(mr, name)) for name in
                ('req_to_token_pool', 'token_to_kv_pool', 'token_to_kv_pool_allocator')}
        assert pool.size >= 32 and pool.req_to_token.shape[1] >= 64
        assert pool.mamba_pool.size >= 32
        ids = torch.arange(1, 33, device=mr.device, dtype=torch.int64)
        pool.req_index_to_mamba_index_mapping[ids] = ids.to(torch.int32)
        loc = torch.arange(64, 64 + 2048, device=mr.device, dtype=torch.int64)
        pool.req_to_token[ids, :64] = loc.reshape(32, 64).to(torch.int32)
        torch.cuda.synchronize(mr.device)
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated(mr.device)
        torch.cuda.reset_peak_memory_stats(mr.device)
        # BaseRunner's abstract methods are unused by its dummy forward.
        class ProbeRunner(base.BaseRunner):
            can_run_graph = lambda *a, **k: False
            load_batch = lambda *a, **k: None
            execute = lambda *a, **k: None
        helper = ProbeRunner(mr)
        buffers = helper._alloc_dummy_decode_buffers(32, num_tokens_per_req=64,
                                                     allocate_logits_buffer=False)
        buffers.req_pool_indices.copy_(ids)
        buffers.out_cache_loc.copy_(loc)
        positions = torch.arange(64, device=mr.device, dtype=torch.int64).repeat(32)
        buffers.positions.copy_(positions)
        buffers.mrope_positions.copy_(positions.expand(3, -1))
        run = _prefill_dummy_method(base)
        with torch.inference_mode():
            run(helper, batch_size=32, buffers=buffers,
                forward_mode_override=ForwardMode.EXTEND, extend_num_tokens_per_req=64)
        torch.cuda.synchronize(mr.device)
        prefill_peak = torch.cuda.max_memory_allocated(mr.device) - before
        del run, positions, loc, ids, buffers, helper
        buffers = helper = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(mr.device)
        before_indexer = torch.cuda.memory_allocated(mr.device)
        torch.cuda.reset_peak_memory_stats(mr.device)
        with torch.inference_mode():
            _max_context_scorer(mr)
        torch.cuda.synchronize(mr.device)
        indexer_peak = torch.cuda.max_memory_allocated(mr.device) - before_indexer
        result = dict(prefill_zero_prefix_peak_bytes=int(prefill_peak),
                      context131072_indexer_only_peak_bytes=int(indexer_peak),
                      backend_persistent_bytes=int(backend_persistent),
                      sum_estimate_bytes=int(prefill_peak + indexer_peak + backend_persistent),
                      measurement='two separate PyTorch allocator peaks; NOT a full-context forward',
                      coverage='target prefill and standalone QSA scorer only')
        log.warning('SGLANG_EXPERIMENTAL_PRE_KV_PROBE %s', json.dumps(result, sort_keys=True))
        return result
    finally:
        KVCacheConfigurator._resolve_memory_pool_config = old_resolve
        base.set_is_extend_in_batch(False)
        helper = buffers = None
        if allocated:
            set_global_indexer_capturer(old_indexer)
            set_global_experts_capturer(old_experts)
            for name in ('memory_pool_config', 'req_to_token_pool', 'token_to_kv_pool',
                         'token_to_kv_pool_allocator', 'kv_cache_configurator',
                         '_unified_memory_pool', 'attn_backend', 'decode_attn_backend',
                         'decode_attn_backend_group', 'ngram_embedding_manager',
                         'canary_manager', 'graph_shared_output'):
                setattr(mr, name, None)
            pool = None
            gc.collect()
            torch.cuda.synchronize(mr.device)
            torch.cuda.empty_cache()
            leaked = [name for name, ref in refs.items() if ref() is not None]
            if leaked:
                raise RuntimeError(f'SGLANG temporary pool teardown retained references: {leaked}')
