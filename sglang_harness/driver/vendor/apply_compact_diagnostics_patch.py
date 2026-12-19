"""Install compact-state counters after the compact Mamba overlay."""
import argparse
from pathlib import Path

COMPACT = 'sglang/srt/mem_cache/mamba_compact.py'
COMPONENT = 'sglang/srt/mem_cache/unified_cache/components/mamba_component.py'
ARGS = 'sglang/srt/server_args.py'
MARK = '# compact-diagnostics overlay'
OLD = '    return os.environ.get("SGLANG_MAMBA_COMPACT_STATE") == "1"\n'
NEW = '''    enabled = os.environ.get("SGLANG_MAMBA_COMPACT_STATE") == "1"
    if enabled:
        _start_compact_diagnostics()
    return enabled
'''
EXTRA = '''
# compact-diagnostics overlay
import json
import threading

_compact_counts = {"enabled_checks": 0, "host_restore_plans": 0, "pressure_checks": 0}
_compact_started = False
_compact_lock = threading.Lock()

def compact_count(name):
    with _compact_lock:
        _compact_counts[name] += 1

def _start_compact_diagnostics():
    global _compact_started
    with _compact_lock:
        _compact_counts["enabled_checks"] += 1
        if _compact_started:
            return
        _compact_started = True
    print("SGLANG_FEATURE compact_mamba " + json.dumps({"enabled": True, "slots_per_request": 2}), flush=True)
    def report():
        while True:
            threading.Event().wait(60)
            with _compact_lock:
                counts = dict(_compact_counts)
            print("SGLANG_COUNTER compact_mamba " + json.dumps(counts, sort_keys=True), flush=True)
    threading.Thread(target=report, daemon=True).start()
'''
RESTORE = '''                return [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        device_indices=mamba_pool_idx.unsqueeze(0),
'''
RESTORE_NEW = '''                # compact-diagnostics overlay
                from sglang.srt.mem_cache.mamba_compact import compact_count
                compact_count("host_restore_plans")
                return [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        device_indices=mamba_pool_idx.unsqueeze(0),
'''
PRESSURE = '    if allocator.schedulable_available_size() >= needed:\n'
PRESSURE_NEW = '    compact_count("pressure_checks")\n' + PRESSURE

def install(root):
    root = Path(root)
    cp, component = root / COMPACT, root / COMPONENT
    args = root / ARGS
    a, b, c = cp.read_text(), component.read_text(), args.read_text()
    guard = '        raise ValueError("SGLANG_MAMBA_COMPACT_STATE=1 requires " + ", ".join(missing))'
    warning = '        print("WARN compact_mamba requires " + ", ".join(missing), flush=True)'
    if MARK in a and MARK in b:
        return
    if MARK in a or MARK in b or a.count(OLD) != 1 or a.count(PRESSURE) != 1 or b.count(RESTORE) != 1 or c.count(guard) != 1:
        raise ValueError('Cannot install compact diagnostics: source point is absent or ambiguous')
    cp.write_text(a.replace(OLD, NEW).replace(PRESSURE, PRESSURE_NEW) + EXTRA)
    component.write_text(b.replace(RESTORE, RESTORE_NEW))
    args.write_text(c.replace(guard, warning))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-root', required=True)
    install(parser.parse_args().runtime_root)
