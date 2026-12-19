"""Install opt-in draft compressed-key backup into the existing QSA host pool."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

QSA = Path('sglang/srt/mem_cache/pool_host/qsa.py')
HELPER = Path('sglang/srt/mem_cache/qsa_draft_backup_feature.py')
MARK = '# qsa-draft-backup overlay'
ANCHOR = '''            self._split_backup_from_device(
                device_pool, host_indices, device_indices, io_backend
            )
            return
'''
PATCH = '''            self._split_backup_from_device(
                device_pool, host_indices, device_indices, io_backend
            )
            # qsa-draft-backup overlay
            if os.environ.get("SGLANG_QSA_DRAFT_HOST_BACKUP") == "1" and device_pool is self.device_pool:
                draft_count = len(self.mtp_draft_device_pools)
                if draft_count == 1:
                    self._split_backup_from_device(
                        self.mtp_draft_device_pools[0], host_indices, device_indices, io_backend
                    )
                elif draft_count > 1:
                    print("WARN qsa_draft_backup multiple draft pools unsupported", flush=True)
                try:
                    from sglang.srt.mem_cache.qsa_draft_backup_feature import count_backup
                    count_backup(1 if draft_count == 1 else 0)
                except Exception as exc:
                    print("WARN qsa_draft_backup_counter " + str(exc), flush=True)
            return
'''
FEATURE = '''"""Optional QSA draft-host-backup activity markers."""
import json
import threading

_lock = threading.Lock()
_counts = {"target_backup_plans": 0, "draft_backup_plans": 0}

def count_backup(draft_pools):
    with _lock:
        _counts["target_backup_plans"] += 1
        _counts["draft_backup_plans"] += draft_pools

def start():
    print("SGLANG_FEATURE qsa_draft_host_backup " + json.dumps({"enabled": True}), flush=True)
    def report():
        while True:
            threading.Event().wait(60)
            with _lock:
                counts = dict(_counts)
            print("SGLANG_COUNTER qsa_draft_host_backup " + json.dumps(counts, sort_keys=True), flush=True)
    threading.Thread(target=report, daemon=True).start()
'''
BOOT = '''# qsa-draft-backup boot marker
if os.environ.get("SGLANG_QSA_DRAFT_HOST_BACKUP") == "1":
    try:
        from sglang.srt.mem_cache.qsa_draft_backup_feature import start
        start()
    except Exception as exc:
        print("WARN qsa_draft_backup_boot " + str(exc), flush=True)
'''

def patch_source(source: str) -> str:
    if MARK in source:
        return source
    if source.count(ANCHOR) != 1:
        raise ValueError('QSA backup source point absent or ambiguous')
    if '\nimport os\n' not in source:
        source = source.replace('import logging\n', 'import logging\nimport os\n', 1)
    source = source.replace(ANCHOR, PATCH, 1)
    source = source.replace('logger = logging.getLogger(__name__)\n',
                            'logger = logging.getLogger(__name__)\n\n' + BOOT, 1)
    ast.parse(source)
    return source

def install(runtime_root: Path):
    root = Path(runtime_root)
    path = root / QSA
    source = patch_source(path.read_text())
    helper = root / HELPER
    helper.write_text(FEATURE)
    path.write_text(source)
    return {'qsa': str(path), 'helper': str(helper)}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-root', type=Path, required=True)
    print(install(parser.parse_args().runtime_root))
