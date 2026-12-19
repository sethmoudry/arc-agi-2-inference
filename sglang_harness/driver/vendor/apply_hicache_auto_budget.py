#!/usr/bin/env python3
"""Install the late, source-pinned HiCache budget hook after pair-phase2."""

import ast
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
HELPER_SOURCE = ROOT.parent/'runtime/vendor/host_budget.py'
HOOK_MARKER = 'SGLANG_HICACHE_AUTO_BUDGET_LATE_POOL'
HOOK = '''    # SGLANG_HICACHE_AUTO_BUDGET_LATE_POOL
    if os.environ.get("SGLANG_HICACHE_AUTO_BUDGET") == "1":
        from sglang_int3.host_budget import apply_runtime_hicache_budget

        apply_runtime_hicache_budget(params.tp_cache_group, get_memory())
'''


def atomic_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def patch_assembler(source):
    tree = ast.parse(source)
    names = {'build_hybrid_mamba_stack', 'build_hybrid_mamba_swa_stack'}
    targets = [node for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in targets} != names:
        print('WARN hicache_assembly_functions ' + json.dumps({'found': sorted(node.name for node in targets)}), flush=True)
    if HOOK_MARKER in source:
        return source
    lines = source.splitlines(keepends=True)
    for node in sorted(targets, key=lambda item: item.body[0].lineno, reverse=True):
        index = node.body[0].lineno - 1
        lines.insert(index, HOOK)
    result = ''.join(lines)
    ast.parse(result)
    return result


def apply(runtime_config=None):
    config_path = Path(runtime_config or ROOT/'receipts/runtime_config.json')
    config = json.loads(config_path.read_text())
    site = Path(config['site'])
    assembler = site/'sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py'
    helper = site/'sglang_int3/host_budget.py'
    receipt_dir = ROOT/'receipts/hicache_auto_patch'
    receipt_path = receipt_dir/'receipt.json'
    helper_bytes = HELPER_SOURCE.read_bytes()
    before = assembler.read_bytes()
    patched = patch_assembler(before.decode()).encode()
    atomic_write(helper, helper_bytes)
    try:
        atomic_write(assembler, patched)
        receipt = {
            'status': 'APPLIED',
            'assembler_path': str(assembler),
            'helper_path': str(helper),
            'hook_marker': HOOK_MARKER,
        }
        atomic_write(receipt_path, (json.dumps(receipt, sort_keys=True, indent=2)+'\n').encode())
    except BaseException:
        atomic_write(assembler, before)
        helper.unlink(missing_ok=True)
        raise
    print('SGLANG_HICACHE_AUTO_PATCH '+json.dumps(receipt, sort_keys=True), flush=True)
    return receipt


if __name__ == '__main__':
    apply()
