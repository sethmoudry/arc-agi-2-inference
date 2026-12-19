"""Keep a zero byte-based HiCache request out of ratio-based sizing.

Set both SGLANG_HICACHE_RESPECT_ZERO_BUDGET=1 and an explicit
SGLANG_HICACHE_BYTES_PER_RANK value before setup and server boot. The
existing constructor still adds one padding page. This patch changes no
cache contents, model operations, or budget-selection policy.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

BASE = Path('sglang/srt/mem_cache/pool_host/base.py')
MARKER = '# Respect an explicit zero HiCache byte budget.'
ANCHOR = '''        if host_size > 0:
            self.size = sync_fixed_hicache_size(
                int(host_size * 1e9 // self.size_per_token), host_size
            )
        else:
            self.size = int(device_pool.size * host_to_device_ratio)
'''
REPLACEMENT = '''        # Respect an explicit zero HiCache byte budget.
        if (os.environ.get("SGLANG_HICACHE_RESPECT_ZERO_BUDGET") == "1"
                and os.environ.get("SGLANG_HICACHE_BYTES_PER_RANK")
                and host_size == 0):
            self.size = 0
            logger.warning(
                "HiCache %s uses the explicit zero byte budget; one padding page remains.",
                pool_label,
            )
            print("SGLANG_HICACHE_ZERO_BUDGET " + json.dumps({
                "pool_label": pool_label,
                "requested_host_size": host_size,
                "padding_tokens": self.page_size,
                "padding_bytes": self.page_size * self.size_per_token,
            }, sort_keys=True), flush=True)
        elif host_size > 0:
            self.size = sync_fixed_hicache_size(
                int(host_size * 1e9 // self.size_per_token), host_size
            )
        else:
            self.size = int(device_pool.size * host_to_device_ratio)
'''


def _warning(reason):
    print('WARN hicache_zero_budget ' + json.dumps({'reason': reason}), flush=True)


def patch_text(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        _warning('Host pool source cannot be parsed; source retained')
        return source
    constructors = [method for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == 'HostKVCache'
        for method in node.body if isinstance(method, ast.FunctionDef) and method.name == '__init__']
    if len(constructors) != 1:
        _warning('Expected one host pool constructor; source retained')
        return source
    method = constructors[0]
    lines = source.splitlines(keepends=True)
    body = ''.join(lines[method.lineno - 1:method.end_lineno])
    if MARKER in body and REPLACEMENT in body:
        return source
    if body.count(ANCHOR) != 1 or MARKER in body:
        _warning('Unsupported host pool size branch; source retained')
        return source
    patched_body = body.replace(ANCHOR, REPLACEMENT, 1)
    lines[method.lineno - 1:method.end_lineno] = [patched_body]
    patched = ''.join(lines)
    imports = {alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    additions = ''.join('import ' + name + '\n' for name in ('json', 'os') if name not in imports)
    if additions:
        # Keep module documentation and future imports in their original order.
        last_future = max((node.end_lineno for node in tree.body
                           if isinstance(node, ast.ImportFrom) and node.module == '__future__'), default=0)
        if not last_future and tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
            last_future = tree.body[0].end_lineno
        lines = patched.splitlines(keepends=True)
        lines.insert(last_future, additions)
        patched = ''.join(lines)
    try:
        compile(patched, str(BASE), 'exec')
    except SyntaxError:
        _warning('Patched host pool source cannot be compiled; source retained')
        return source
    return patched


def install(site):
    path = Path(site) / BASE
    try:
        before = path.read_bytes()
        source = before.decode('utf-8')
    except (OSError, UnicodeError) as exc:
        _warning('Host pool source unavailable: ' + str(exc))
        return {'installed': False, 'changed': False, 'path': str(path)}
    patched = patch_text(source)
    after = patched.encode('utf-8')
    if after != before:
        path.write_bytes(after)
    return {'installed': REPLACEMENT in patched, 'changed': after != before,
            'path': str(path), 'before_sha256': hashlib.sha256(before).hexdigest(),
            'after_sha256': hashlib.sha256(after).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, required=True)
    print(json.dumps(install(parser.parse_args().site), sort_keys=True))
