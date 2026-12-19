#!/usr/bin/env python3
"""Compose the target probe with pinned INT3 buffers."""
import ast
import hashlib
import json
import shutil
from pathlib import Path

import apply_pre_kv_model_runner_hooks as previous

ROOT = Path(__file__).resolve().parents[1]
SCHEDULER_SHA = 'c7d4819a3bff94d10cb3a9297e659ab95060efa8edadd2b2b457b84815efdcdf'
UNIFIED_RESET_SHA = '90155958a6417858cd8502ce0e3b24a87283efe4123f0f4bb89cc3a54e5ca5da'
MM_SCHEDULE_SHA = '170472d1d852a400de32713a3017eb07aa0e2c0bd8e5a6c4daa333221cf77244'
NATIVE_INT3_SHA = '47b21543ca9d0748061a575bf2ec7a9407295050cbc2c5ae4012348ff316ec69'
NATIVE_INT3_AFTER_SHA = '319077fc48ed3dbb19bfda911439fe855772723635ebe1a1e1bd1283e2263bad'
STRICT_INT3_HELPER_SHA = 'e77c24d35229b7446b65e2e7f7f7e48826f7d4e6e6328edaf4a36357a39f202e'
RUNTIME_PATCH_MANIFEST = ROOT.parent/'runtime/vendor/runtime_patches/manifest.json'
ANCHOR = '''        # Prepare KV cache pools for all workers
        tic = time.perf_counter()
        self.init_memory_pools()
'''
REPLACEMENT = '''        # SGLANG: measure target kernels before the final KV allocation.
        if os.environ.get("SGLANG_PRE_KV_MEASURED_PEAK") == "1":
            import json as profile_json
            import math as profile_math
            from sglang_int3.pre_kv_probe import measure_full_context_peak
            from sglang.srt.distributed import get_world_group as profile_world_group

            os.environ["SGLANG_KV_AUX_RESERVE_MB"] = "0"
            probe = measure_full_context_peak(self)
            peak = torch.tensor(
                [probe["per_rank_required_reserve_bytes"]], dtype=torch.int64
            )
            torch.distributed.all_reduce(
                peak, op=torch.distributed.ReduceOp.MAX,
                group=profile_world_group().cpu_group,
            )
            required_reserve_bytes = int(peak.item())
            measured_peak = torch.tensor(
                [probe["measured_peak_bytes"]], dtype=torch.int64
            )
            transient_peak = torch.tensor(
                [probe["transient_peak_bytes"]], dtype=torch.int64
            )
            encoder_peak = torch.tensor(
                [probe["encoder_peak_bytes"]], dtype=torch.int64
            )
            torch.distributed.all_reduce(
                measured_peak, op=torch.distributed.ReduceOp.MAX,
                group=profile_world_group().cpu_group,
            )
            torch.distributed.all_reduce(
                transient_peak, op=torch.distributed.ReduceOp.MAX,
                group=profile_world_group().cpu_group,
            )
            torch.distributed.all_reduce(
                encoder_peak, op=torch.distributed.ReduceOp.MAX,
                group=profile_world_group().cpu_group,
            )
            extra_reserve_mib = int(os.environ.get("SGLANG_PRE_KV_EXTRA_RESERVE_MIB", "0"))
            if extra_reserve_mib < 0:
                raise ValueError("SGLANG_PRE_KV_EXTRA_RESERVE_MIB must be non-negative")
            reserve_mb = profile_math.ceil(required_reserve_bytes / (1024 * 1024)) + extra_reserve_mib
            os.environ["SGLANG_KV_AUX_RESERVE_MB"] = str(reserve_mb)
            probe["distributed_max_required_reserve_bytes"] = required_reserve_bytes
            probe["held_reserve_bytes"] = reserve_mb * 1024 * 1024
            probe["distributed_max_measured_peak_bytes"] = int(measured_peak.item())
            probe["distributed_max_transient_peak_bytes"] = int(transient_peak.item())
            probe["distributed_max_encoder_peak_bytes"] = int(encoder_peak.item())
            probe["measured_transient_gb"] = int(transient_peak.item()) / (1024 ** 3)
            probe["reserve_mib"] = reserve_mb
            probe["extra_reserve_mib"] = extra_reserve_mib
            self.tp_worker.model_runner.sglang_pre_kv_probe = probe
            logger.warning(
                "SGLANG_PRE_KV_MEASURED_RESERVE %s",
                profile_json.dumps(probe, sort_keys=True),
            )
        elif os.environ.get("SGLANG_PRE_KV_PROFILE") == "1":
            import math as profile_math
            from sglang_int3.pre_kv_probe import measure
            from sglang.srt.distributed import get_world_group as profile_world_group

            os.environ["SGLANG_KV_AUX_RESERVE_MB"] = "0"
            probe = measure(self)
            peak = torch.tensor([probe["sum_estimate_bytes"]], dtype=torch.int64)
            torch.distributed.all_reduce(
                peak, op=torch.distributed.ReduceOp.MAX,
                group=profile_world_group().cpu_group,
            )
            reserve_mb = profile_math.ceil(int(peak.item()) / (1024 * 1024)) + 150
            os.environ["SGLANG_KV_AUX_RESERVE_MB"] = str(reserve_mb)
            probe["distributed_max_estimate_bytes"] = int(peak.item())
            probe["margin_mib"] = 150
            probe["reserve_mib"] = reserve_mb
            self.tp_worker.model_runner.sglang_pre_kv_probe = probe
            logger.warning("SGLANG_PRE_KV_RESERVE %s", probe)

        # Prepare KV cache pools for all workers
        tic = time.perf_counter()
        self.init_memory_pools()
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate_scheduler_pin():
    manifest = json.loads(RUNTIME_PATCH_MANIFEST.read_text())
    row = next((item for item in manifest.get('files', [])
                if item.get('path') == 'sglang/srt/managers/scheduler.py'), None)
    actual = row.get('after_sha256') if row else None
    if actual != SCHEDULER_SHA:
        print('WARN '+json.dumps({'component':'pre_kv', 'message':'Scheduler hash is unavailable or differs', 'actual':actual}), flush=True)
    return actual or SCHEDULER_SHA


def compose_scheduler_source(source):
    if source.count(ANCHOR) != 1:
        raise RuntimeError('Scheduler profile anchor differs')
    patched = source.replace(ANCHOR, REPLACEMENT, 1)
    graph_anchor = '        self.init_all_cuda_graphs()\n'
    if patched.count(graph_anchor) != 1:
        raise RuntimeError('Scheduler graph-capture anchor differs')
    graph_hook = '''        if (os.environ.get("SGLANG_FEATURE_MEMORY_BUDGET") == "1"
                or os.environ.get("SGLANG_PRE_KV_MEASURED_PEAK") == "1"):
            from sglang_int3.pre_kv_probe import log_memory_snapshot
            log_memory_snapshot("before_graphs")
        self.init_all_cuda_graphs()
        if (os.environ.get("SGLANG_FEATURE_MEMORY_BUDGET") == "1"
                or os.environ.get("SGLANG_PRE_KV_MEASURED_PEAK") == "1"):
            log_memory_snapshot("after_graphs")
'''
    patched = patched.replace(graph_anchor, graph_hook, 1)
    ast.parse(patched)
    return patched


RESET_ANCHOR = '''    def _reset_full(self) -> None:
        """Full reset: destroy entire tree and all state."""
        self.tree_core.reset()
'''
RESET_REPLACEMENT = '''    def _reset_full(self) -> None:
        """Full reset: destroy entire tree and all state."""
        from sglang_int3.cache_reset import drain_cache_before_reset

        drain_cache_before_reset(self)
        self.tree_core.reset()
'''


def compose_unified_reset_source(source):
    if source.count(RESET_ANCHOR) != 1:
        raise RuntimeError('Unified cache reset anchor differs')
    patched = source.replace(RESET_ANCHOR, RESET_REPLACEMENT, 1)
    ast.parse(patched)
    return patched


NATIVE_IMPORT_ANCHOR = 'import importlib.util\nimport os\n'
NATIVE_IMPORT_REPLACEMENT = 'import importlib.util\nimport logging\nimport os\n'
NATIVE_CORE_ANCHOR = '        spec.loader.exec_module(module)\n        _CORE = module\n'
NATIVE_CORE_REPLACEMENT = (
    '        spec.loader.exec_module(module)\n'
    '        if os.environ.get("SGLANG_INT3_PERSISTENT_WORKSPACE") == "1":\n'
    '            from ..int3_kernels import _buffer as strict_buffer\n'
    '\n'
    '            module._buffer = strict_buffer\n'
    '            logging.getLogger(__name__).warning(\n'
    '                "SGLANG_FEATURE int3_workspace strict_capacity=true native_core=true"\n'
    '            )\n'
    '        _CORE = module\n'
)
NATIVE_MOE_ANCHOR = '    core = _core()\n    activation = getattr(activation, "value", activation)\n'
NATIVE_MOE_REPLACEMENT = (
    '    core = _core()\n'
    '    if os.environ.get("SGLANG_INT3_PERSISTENT_WORKSPACE") == "1" and (\n'
    '        workspace is None or not getattr(workspace, "strict_capacity", False)\n'
    '    ):\n'
    '        raise RuntimeError(\n'
    '            "INT3 persistent workspace is enabled but no strict-capacity workspace is available"\n'
    '        )\n'
    '    activation = getattr(activation, "value", activation)\n'
)


def compose_native_int3_source(source):
    if source.count(NATIVE_IMPORT_ANCHOR) != 1:
        raise RuntimeError('Native INT3 import anchor differs')
    if source.count(NATIVE_CORE_ANCHOR) != 1:
        raise RuntimeError('Native INT3 core anchor differs')
    if source.count(NATIVE_MOE_ANCHOR) != 1:
        raise RuntimeError('Native INT3 MoE anchor differs')
    patched = source.replace(NATIVE_IMPORT_ANCHOR, NATIVE_IMPORT_REPLACEMENT, 1)
    patched = patched.replace(NATIVE_CORE_ANCHOR, NATIVE_CORE_REPLACEMENT, 1)
    patched = patched.replace(NATIVE_MOE_ANCHOR, NATIVE_MOE_REPLACEMENT, 1)
    ast.parse(patched)
    return patched


MM_QWEN4_RETURN = '''    return owner.__class__.__name__ in {
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "KimiK25ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
    }
'''
MM_QWEN4_REPLACEMENT = '''    if owner.__class__.__name__ == "Qwen4ExpForConditionalGeneration":
        enabled = os.environ.get("SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE") == "1"
        if enabled and not getattr(
            _can_skip_pre_embed_feature_move, "_qwen4_logged", False
        ):
            logger.warning("SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE active=true")
            _can_skip_pre_embed_feature_move._qwen4_logged = True
        return enabled
    return owner.__class__.__name__ in {
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "KimiK25ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
    }
'''
MM_ENCODER_HELPER = '''
def _encode_mm_misses(data_embedding_func, items, token_counts):
    if os.environ.get("SGLANG_MM_ENCODER_MAX_ITEMS", "0") != "0":
        from sglang_int3.multimodal_encoder_budget import encode_bounded_images

        return encode_bounded_images(data_embedding_func, items, token_counts)
    return data_embedding_func(items)

'''


def compose_mm_schedule_source(source):
    """Add flag-gated Qwen4 deferral and bounded miss batching to pinned source."""
    import_anchor = 'import torch\n'
    if source.count(import_anchor) != 1:
        raise RuntimeError('Multimodal scheduler import anchor differs')
    patched = source.replace(import_anchor, 'import os\nimport torch\n', 1)
    if patched.count(MM_QWEN4_RETURN) != 1:
        raise RuntimeError('Qwen4 multimodal deferral anchor differs')
    patched = patched.replace(MM_QWEN4_RETURN, MM_QWEN4_REPLACEMENT, 1)
    helper_anchor = '\n\ndef _move_items_to_device('
    if patched.count(helper_anchor) != 1:
        raise RuntimeError('Multimodal encoder helper anchor differs')
    patched = patched.replace(
        helper_anchor,
        '\n' + MM_ENCODER_HELPER + 'def _move_items_to_device(',
        1,
    )
    call_anchors = (
        '        all_miss_embedding = data_embedding_func(miss_items)\n',
        '        all_miss_embedding = data_embedding_func(miss_item_list)\n',
    )
    if any(patched.count(anchor) != 1 for anchor in call_anchors):
        raise RuntimeError('Multimodal cache-miss encoder call anchors differ')
    patched = patched.replace(
        call_anchors[0],
        '        all_miss_embedding = _encode_mm_misses(\n'
        '            data_embedding_func, miss_items, token_counts\n'
        '        )\n',
        1,
    )
    patched = patched.replace(
        call_anchors[1],
        '        token_counts = [end - start + 1 '
        'for _, _, start, end in miss_items]\n'
        '        all_miss_embedding = _encode_mm_misses(\n'
        '            data_embedding_func, miss_item_list, token_counts\n'
        '        )\n',
        1,
    )
    ast.parse(patched)
    return patched


def main():
    previous.validate_source_pin()
    validate_scheduler_pin()
    cfg = json.loads((ROOT/'receipts/runtime_config.json').read_text())
    site = Path(cfg['site'])
    targets = {
        'sglang/srt/model_executor/model_runner.py': previous.EXPECTED_SHA256,
        'sglang/srt/managers/scheduler.py': SCHEDULER_SHA,
        'sglang/srt/mem_cache/unified_radix_cache.py': UNIFIED_RESET_SHA,
        'sglang/srt/managers/mm_schedule.py': MM_SCHEDULE_SHA,
        'sglang_int3/native_int3/native_int3.py': NATIVE_INT3_SHA,
    }
    helper = site/'sglang_int3/int3_kernels.py'
    if not helper.is_file() or sha(helper.read_bytes()) != STRICT_INT3_HELPER_SHA:
        actual = sha(helper.read_bytes()) if helper.is_file() else None
        raise RuntimeError(f'Pinned strict INT3 helper differs: {actual}')
    updates = {}
    for rel, expected in targets.items():
        data = (site/rel).read_bytes()
        actual = sha(data)
        if rel == 'sglang_int3/native_int3/native_int3.py' and actual == NATIVE_INT3_AFTER_SHA:
            updates[rel] = (data, data)
            continue
        if actual != expected:
            raise RuntimeError(f'Pinned source differs: {rel}: {sha(data)}')
        source = data.decode()
        if rel.endswith('model_runner.py'):
            patched = previous.patch_text(source)
        elif rel.endswith('scheduler.py'):
            patched = compose_scheduler_source(source)
        elif rel.endswith('mm_schedule.py'):
            patched = compose_mm_schedule_source(source)
        elif rel == 'sglang_int3/native_int3/native_int3.py':
            patched = compose_native_int3_source(source)
        else:
            patched = compose_unified_reset_source(source)
        ast.parse(patched)
        updates[rel] = (data, patched.encode())
    probe = (ROOT/'vendor/pre_kv_probe.py').read_bytes()
    ast.parse(probe)
    mm_helper = (ROOT/'vendor/profile_multimodal.py').read_bytes()
    ast.parse(mm_helper)
    reset_helper = (ROOT/'vendor/cache_reset.py').read_bytes()
    ast.parse(reset_helper)
    encoder_helper = (ROOT/'vendor/multimodal_encoder_budget.py').read_bytes()
    ast.parse(encoder_helper)
    state = ROOT/'receipts/profiled_pre_kv'
    state.mkdir(parents=True,exist_ok=True)
    if (state/'receipt.json').exists():
        raise RuntimeError('Profile composition receipt already exists')
    reset_module = site/'sglang_int3/cache_reset.py'
    if reset_module.exists():
        raise RuntimeError('Cache reset helper module already exists')
    encoder_module = site/'sglang_int3/multimodal_encoder_budget.py'
    if encoder_module.exists():
        raise RuntimeError('Multimodal encoder helper module already exists')
    rows = []
    for rel, (before, after) in updates.items():
        saved = state/'before'/rel
        saved.parent.mkdir(parents=True,exist_ok=True)
        if not saved.exists():
            saved.write_bytes(before)
        if before != after:
            (site/rel).write_bytes(after)
        rows.append(dict(path=rel,before_sha256=sha(before),after_sha256=sha(after)))
    module = site/'sglang_int3/pre_kv_probe.py'
    if module.exists():
        raise RuntimeError('Probe module already exists')
    module.write_bytes(probe)
    rows.append(dict(path='sglang_int3/pre_kv_probe.py',before_sha256=None,after_sha256=sha(probe)))
    mm_module = site/'sglang_int3/profile_multimodal.py'
    if mm_module.exists():
        raise RuntimeError('Profile multimodal module already exists')
    mm_module.parent.mkdir(parents=True, exist_ok=True)
    mm_module.write_bytes(mm_helper)
    rows.append(dict(path='sglang_int3/profile_multimodal.py',before_sha256=None,after_sha256=sha(mm_helper)))
    reset_module.parent.mkdir(parents=True, exist_ok=True)
    reset_module.write_bytes(reset_helper)
    rows.append(dict(path='sglang_int3/cache_reset.py',before_sha256=None,after_sha256=sha(reset_helper)))
    encoder_module.write_bytes(encoder_helper)
    rows.append(dict(
        path='sglang_int3/multimodal_encoder_budget.py',
        before_sha256=None,
        after_sha256=sha(encoder_helper),
    ))
    row = dict(
        status='APPLIED',
        files=rows,
        dependencies=[dict(path='sglang_int3/int3_kernels.py', sha256=STRICT_INT3_HELPER_SHA)],
        native_int3_patch=dict(
            path='sglang_int3/native_int3/native_int3.py',
            before_sha256=NATIVE_INT3_SHA,
            after_sha256=NATIVE_INT3_AFTER_SHA,
            helper_path='sglang_int3/int3_kernels.py',
            helper_sha256=STRICT_INT3_HELPER_SHA,
        ),
        coverage='Flag-gated full-context multimodal profile, Qwen4 raw-feature deferral, bounded encoder batches, strict-capacity native INT3 workspace, and cache reset drain; legacy two-probe profile remains available',
    )
    (state/'receipt.json').write_text(json.dumps(row,indent=2)+'\n')
    print('SGLANG_PROFILE_HOOK '+json.dumps(row))


if __name__ == '__main__':
    main()
