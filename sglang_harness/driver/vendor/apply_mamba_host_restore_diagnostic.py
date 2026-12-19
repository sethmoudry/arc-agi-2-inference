"""Install a one-shot equality check after compact Mamba host restores."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

COMPONENT = Path('sglang/srt/mem_cache/unified_cache/components/mamba_component.py')
TRANSFER = Path('sglang/srt/mem_cache/l2_transfer.py')
TREE_CORE = Path('sglang/srt/mem_cache/unified_cache/unified_tree_core.py')
MARK = '# mamba-host-restore-diagnostic overlay'
BOOT_MARK = '# mamba-host-restore-diagnostic boot marker'
REQUEST_ANCHOR = '''        node = self.node_by_id(node_id)
        kv_xfer = self.components_by_type[BASE_COMPONENT_TYPE].build_hicache_transfers(
'''
REQUEST_INSERT = '''        node = self.node_by_id(node_id)
        # mamba-host-restore-diagnostic overlay
        if req is not None and os.environ.get("SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC") == "1":
            from sglang.srt.mem_cache.mamba_host_restore_diagnostic import register_restore_request_node
            register_restore_request_node(req, node_id)
        kv_xfer = self.components_by_type[BASE_COMPONENT_TYPE].build_hicache_transfers(
'''
PLAN_ANCHOR = '''                if cd.host_value is None:
                    return None
'''
PLAN_INSERT = PLAN_ANCHOR + '''                # mamba-host-restore-diagnostic overlay
                if os.environ.get("SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC") == "1":
                    from sglang.srt.mem_cache.mamba_host_restore_diagnostic import register_host_restore_plan
                    register_host_restore_plan(node, cd.host_value, mamba_pool_idx.unsqueeze(0))
'''
TRANSFER_ANCHOR = '''            ack_finish.record()
            self._record_stream(transfers, self.host_to_device_stream)
'''
TRANSFER_INSERT = '''            ack_finish.record()
            # mamba-host-restore-diagnostic overlay
            if diagnostic_snapshot_enabled:
                from sglang.srt.mem_cache.mamba_host_restore_diagnostic import verify_completed_host_restore
                verify_completed_host_restore(transfers, ack_finish, layer_num=layer_num)
            self._record_stream(transfers, self.host_to_device_stream)
'''
RELEASE_ANCHOR = '''        primary = transfers[0] if transfers else None
        with device_module.stream(self.host_to_device_stream):
            start_event.wait(self.host_to_device_stream)
            ack_start.record()
'''
RELEASE_INSERT = '''        primary = transfers[0] if transfers else None
        diagnostic_snapshot_enabled = False
        with device_module.stream(self.host_to_device_stream):
            start_event.wait(self.host_to_device_stream)
            ack_start.record()
            if os.environ.get("SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC") == "1":
                from sglang.srt.mem_cache.mamba_host_restore_diagnostic import begin_restore_snapshot
                diagnostic_snapshot_enabled = begin_restore_snapshot(transfers, layer_num)
'''
SIBLING_SNAPSHOT_ANCHOR = '''                    if load_slot_siblings is not None:
                        load_slot_siblings(
                            transfer.device_pool,
                            transfer.host_indices,
                            transfer.device_indices,
                            self.io_backend,
                        )
'''
SIBLING_SNAPSHOT_INSERT = SIBLING_SNAPSHOT_ANCHOR + '''                if diagnostic_snapshot_enabled:
                    from sglang.srt.mem_cache.mamba_host_restore_diagnostic import snapshot_restore_siblings
                    snapshot_restore_siblings()
'''
LAYER_DONE_ANCHOR = '''                    if on_layer_done is not None:
                        on_layer_done(layer_id)
'''
LAYER_DONE_INSERT = '''                    if diagnostic_snapshot_enabled:
                        from sglang.srt.mem_cache.mamba_host_restore_diagnostic import snapshot_restore_layer
                        snapshot_restore_layer(layer_id)
                    if on_layer_done is not None:
                        on_layer_done(layer_id)
'''
BOOT_INSERT = '''if os.environ.get("SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC") == "1":
    from sglang.srt.mem_cache.mamba_host_restore_diagnostic import start_diagnostic
    start_diagnostic()
''' + BOOT_MARK + '\n'
HELPER = Path(__file__).with_name('mamba_host_restore_diagnostic.py')


def _replace(source: str, anchor: str, replacement: str) -> str:
    if MARK in source:
        return source
    if source.count(anchor) != 1:
        raise ValueError('Mamba restore diagnostic anchor is absent or ambiguous')
    result = source.replace(anchor, replacement, 1)
    ast.parse(result)
    return result


def _with_os_import(source: str) -> str:
    if '\nimport os\n' in source:
        return source
    future = 'from __future__ import annotations\n'
    if source.count(future) != 1:
        raise ValueError('Mamba restore source lacks its future import')
    return source.replace(future, future + '\nimport os\n', 1)


def _install_boot_hook(source: str) -> str:
    if BOOT_MARK in source:
        return source
    anchor = 'import os\n'
    if source.count(anchor) != 1:
        raise ValueError('L2 transfer source lacks a unique os import for boot hook')
    result = source.replace(anchor, anchor + BOOT_INSERT, 1)
    ast.parse(result)
    return result


def install(runtime_root: Path, helper_source: Path | None = None) -> dict:
    root = Path(runtime_root)
    component, transfer, tree_core = root / COMPONENT, root / TRANSFER, root / TREE_CORE
    component_source = _with_os_import(component.read_text())
    transfer_source = _with_os_import(transfer.read_text())
    core_source = _with_os_import(tree_core.read_text())
    # Upgrade the earlier observer, which passed an integer as a node object.
    core_source = core_source.replace(
        'register_restore_request_node(req.best_match_node)',
        'register_restore_request_node(req, node_id)',
    )
    if MARK in component_source and MARK in transfer_source and MARK in core_source:
        # Keep the helper refreshed if a bundle is re-applied.
        pass
    elif MARK in component_source or MARK in transfer_source or MARK in core_source:
        raise ValueError('Mamba restore diagnostic is only partially installed')
    component.write_text(_replace(component_source, PLAN_ANCHOR, PLAN_INSERT))
    transfer_source = _replace(transfer_source, RELEASE_ANCHOR, RELEASE_INSERT)
    transfer_source = _replace(transfer_source, SIBLING_SNAPSHOT_ANCHOR, SIBLING_SNAPSHOT_INSERT)
    transfer_source = _replace(transfer_source, LAYER_DONE_ANCHOR, LAYER_DONE_INSERT)
    transfer_source = _replace(transfer_source, TRANSFER_ANCHOR, TRANSFER_INSERT)
    transfer.write_text(_install_boot_hook(transfer_source))
    tree_core.write_text(_replace(core_source, REQUEST_ANCHOR, REQUEST_INSERT))
    helper = helper_source or HELPER
    target = root / 'sglang/srt/mem_cache/mamba_host_restore_diagnostic.py'
    target.write_bytes(Path(helper).read_bytes())
    compile(target.read_bytes(), str(target), 'exec')
    return {'component': str(component), 'transfer': str(transfer),
            'tree_core': str(tree_core), 'helper': str(target)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-root', type=Path, required=True)
    parser.add_argument('--helper-source', type=Path, default=None)
    args = parser.parse_args()
    print(install(args.runtime_root, args.helper_source))


if __name__ == '__main__':
    main()
