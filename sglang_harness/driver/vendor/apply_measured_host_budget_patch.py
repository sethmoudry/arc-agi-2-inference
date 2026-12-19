"""Install the opt-in measured host budget after the existing byte overlay.

The existing byte helper remains unchanged. New helper calls use the legacy
functions when SGLANG_HICACHE_TOTAL_HOST_BUDGET is not 'measured'.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ASSEMBLER = Path('sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py')
HELPER = Path('sglang/srt/mem_cache/measured_host_budget.py')
LEGACY_HELPER = Path('sglang/srt/mem_cache/host_cache_bytes.py')
MARKER = '# Measured total host budget with explicit KV and checkpoint shares.'
OLD_IMPORT = '                from sglang.srt.mem_cache.host_cache_bytes import budget, shared_budget\n'
NEW_IMPORT = '                from sglang.srt.mem_cache.measured_host_budget import budget, shared_budget\n'
OLD_TOKENS = '''            host_tokens = int(
                byte_plan["kv_bytes"] // bytes_per_host_token
                if byte_plan is not None else
                kv_qsa_budget * 1e9 // bytes_per_host_token
            )
'''
NEW_TOKENS = '''            # Measured total host budget with explicit KV and checkpoint shares.
            if byte_plan is not None and byte_plan.get("host_budget_policy") == "measured":
                from sglang.srt.mem_cache.measured_host_budget import fit_host_tokens
                host_tokens = fit_host_tokens(
                    byte_plan, bytes_per_host_token=bytes_per_host_token,
                    logical_page_tokens=params.page_size,
                    pool_count=2 + int(split_qsa_mtp_host_pools),
                )
            else:
                host_tokens = int(
                    byte_plan["kv_bytes"] // bytes_per_host_token
                    if byte_plan is not None else
                    kv_qsa_budget * 1e9 // bytes_per_host_token
                )
'''


def warning(message):
    print('WARN measured_host_budget ' + message, flush=True)


def patch_text(source):
    if MARKER in source and NEW_TOKENS in source and NEW_IMPORT in source:
        return source
    if source.count(OLD_IMPORT) != 1 or source.count(OLD_TOKENS) != 1 or MARKER in source:
        warning('unsupported assembler; source retained')
        return source
    patched = source.replace(OLD_IMPORT, NEW_IMPORT, 1).replace(OLD_TOKENS, NEW_TOKENS, 1)
    try:
        compile(patched, str(ASSEMBLER), 'exec')
    except SyntaxError:
        warning('patched assembler cannot compile; source retained')
        return source
    return patched


def install(site, helper_source=None):
    site = Path(site)
    path = site / ASSEMBLER
    helper_source = Path(helper_source) if helper_source else Path(__file__).with_name('measured_host_budget.py')
    try:
        before = path.read_bytes()
        legacy_before = (site / LEGACY_HELPER).read_bytes()
        patched = patch_text(before.decode('utf-8'))
        if MARKER not in patched:
            return {'installed': False, 'changed': False, 'reason': 'unsupported assembler',
                    'accounting_supported': None}
        helper_data = helper_source.read_bytes()
        compile(helper_data, str(HELPER), 'exec')
        # The zero constructor fix is required when no usable KV page fits.
        zero_path = Path(__file__).with_name('apply_hicache_zero_budget_patch.py')
        spec = importlib.util.spec_from_file_location('measured_budget_zero_installer', zero_path)
        zero = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(zero)
        zero_receipt = zero.install(site)
        if not zero_receipt.get('installed'):
            warning('zero-budget constructor unsupported; assembler retained')
            return {'installed': False, 'changed': False, 'reason': 'unsupported zero-budget constructor',
                    'accounting_supported': None, 'zero_budget': zero_receipt}
        target = site / HELPER
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(helper_data)
        after = patched.encode('utf-8')
        path.write_bytes(after)
        return {'installed': True, 'changed': before != after, 'path': str(path),
                'helper_sha256': hashlib.sha256(helper_data).hexdigest(),
                'before_sha256': hashlib.sha256(before).hexdigest(),
                'after_sha256': hashlib.sha256(after).hexdigest(),
                'legacy_helper_sha256': hashlib.sha256(legacy_before).hexdigest(),
                'legacy_helper_unchanged': (site / LEGACY_HELPER).read_bytes() == legacy_before,
                'zero_budget': zero_receipt}
    except (OSError, UnicodeError, SyntaxError, ValueError, ImportError) as exc:
        warning('installation unavailable; source retained: ' + str(exc))
        return {'installed': False, 'changed': False, 'reason': str(exc), 'accounting_supported': None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', '--runtime-root', type=Path, required=True)
    print(json.dumps(install(parser.parse_args().site), sort_keys=True))
