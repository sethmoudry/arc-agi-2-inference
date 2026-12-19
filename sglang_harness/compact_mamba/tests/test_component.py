"""CPU lifecycle tests for compact Mamba COW and host restore."""

import ast
from contextlib import contextmanager
import pathlib
import sys
import types
import unittest
from enum import Enum
from unittest import mock

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "patch/files/sglang/srt/mem_cache/unified_cache/components/mamba_component.py"
)


@contextmanager
def _patch_reclaim(function):
    root = types.ModuleType("sglang")
    root.__path__ = []
    srt = types.ModuleType("sglang.srt")
    srt.__path__ = []
    mem_cache = types.ModuleType("sglang.srt.mem_cache")
    mem_cache.__path__ = []
    helper = types.ModuleType("sglang.srt.mem_cache.mamba_compact")
    helper.reclaim_compact_mamba = function
    root.srt = srt
    srt.mem_cache = mem_cache
    mem_cache.mamba_compact = helper
    with mock.patch.dict(
        sys.modules,
        {
            "sglang": root,
            "sglang.srt": srt,
            "sglang.srt.mem_cache": mem_cache,
            "sglang.srt.mem_cache.mamba_compact": helper,
        },
    ):
        yield


class ComponentType:
    MAMBA = 0


class CacheTransferPhase(str, Enum):
    LOAD_BACK = "load_back"
    BACKUP_HOST = "backup_host"
    BACKUP_STORAGE = "backup_storage"
    PREFETCH = "prefetch"


class PoolName(str, Enum):
    MAMBA = "mamba"


class IncLockRefResult:
    def __init__(self):
        self.skip_lock_node_ids = {}

    def to_dec_params(self):
        return types.SimpleNamespace(skip_lock_node_ids=self.skip_lock_node_ids)


class EvictParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class PoolTransfer:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class PrepareLoadBackResult:
    def __init__(self, allocated_mamba_slot=None):
        self.allocated_mamba_slot = allocated_mamba_slot


class _LRU:
    def __init__(self):
        self.inserted = []
        self.removed = []

    def in_list(self, node):
        return node in self.inserted

    def remove_node(self, node):
        self.removed.append(node)
        if node in self.inserted:
            self.inserted.remove(node)

    def insert_mru(self, node):
        self.inserted.append(node)


def _actual_methods():
    tree = ast.parse(SOURCE.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MambaComponent"
    )
    names = {
        "finalize_match_result_in_cache",
        "_compact_copy_on_write",
        "acquire_component_lock",
        "release_component_lock",
        "build_hicache_transfers",
        "commit_hicache_transfer",
        "prepare_load_back",
        "create_match_validator",
        "_compact_node_load_back_pending",
    }
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    ns = {
        "torch": torch,
        "ComponentType": ComponentType,
        "CacheTransferPhase": CacheTransferPhase,
        "PoolName": PoolName,
        "IncLockRefResult": IncLockRefResult,
        "EvictParams": EvictParams,
        "PoolTransfer": PoolTransfer,
        "PrepareLoadBackResult": PrepareLoadBackResult,
    }
    mod = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(mod), str(SOURCE), "exec"), ns)
    return ns


class CompactMambaComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.methods = _actual_methods()

    def _component(
        self, *, device="cuda:0", copy_error=False, compact=True, available=1
    ):
        events = []
        source = types.SimpleNamespace(
            id=101,
            load_back_pending_id=None,
            component_data=[types.SimpleNamespace(value=torch.tensor([11]), host_value=None, lock_ref=0, host_lock_ref=0)],
        )
        root = types.SimpleNamespace(id=0)
        core = types.SimpleNamespace(
            root_node=root,
            lru_lists={ComponentType.MAMBA: _LRU()},
            host_lru_lists={ComponentType.MAMBA: _LRU()},
            component_evictable_size_={ComponentType.MAMBA: 1},
            component_protected_size_={ComponentType.MAMBA: 0},
            node_by_id=lambda node_id: source if node_id == source.id else root,
            get_component_device_value=lambda node_id, component: source.component_data[0].value,
            _update_evictable_leaf_sets=lambda node: events.append(("tree-update", node.id)),
        )

        class Allocator:
            def __init__(self):
                self.freed = []

            def alloc(self, n):
                events.append(("alloc", source.component_data[0].lock_ref))
                return torch.tensor([4], dtype=torch.int64)

            def schedulable_available_size(self):
                return available

            def free(self, indices):
                self.freed.append(indices.clone())
                events.append(("free", indices.tolist()))

        class DevicePool:
            def copy_from(self, src, dst):
                events.append(("copy", source.component_data[0].lock_ref, src.tolist(), dst.tolist()))
                if copy_error:
                    raise RuntimeError("copy failed")

        class ReqPool:
            def __init__(self):
                self.device = device
                self.mamba_allocator = Allocator()
                self.mamba_pool = DevicePool()

            def translate_mamba_indices(self, indices):
                return indices + 100

        req_pool = ReqPool()
        core.component_has_host_value_only = (
            lambda node_id, component: source.component_data[0].value is None
            and source.component_data[0].host_value is not None
        )
        cache = types.SimpleNamespace(
            req_to_token_pool=req_pool,
            mamba_refresh_on_unlock=False,
            ongoing_load_back={},
            evict_for_alloc=lambda params: events.append(("evict", params.mamba_num)),
            host_pool_group=None,
            tree_core=core,
        )
        component = types.SimpleNamespace(
            cache=cache,
            tree_core=core,
            component_type=ComponentType.MAMBA,
            _compact_mamba_enabled=lambda: compact,
            acquire_component_lock=None,
            release_component_lock=None,
        )
        component.acquire_component_lock = types.MethodType(
            self.methods["acquire_component_lock"], component
        )
        component.release_component_lock = types.MethodType(
            self.methods["release_component_lock"], component
        )
        component._compact_copy_on_write = types.MethodType(
            self.methods["_compact_copy_on_write"], component
        )
        component._compact_node_load_back_pending = types.MethodType(
            self.methods["_compact_node_load_back_pending"], component
        )

        # Log the actual lock operations and let the source refcount show that
        # allocation and copy happen while the Mamba-only pin is held.
        acquire = component.acquire_component_lock
        release = component.release_component_lock

        def logged_acquire(node, result, lock_host=False):
            events.append(("pin", node.id))
            return acquire(node, result, lock_host)

        def logged_release(node, params, lock_host=False):
            events.append(("unpin", node.id))
            return release(node, params, lock_host)

        component.acquire_component_lock = logged_acquire
        component.release_component_lock = logged_release
        return component, source, req_pool, events

    def test_cow_pins_exact_source_through_synchronous_copy(self):
        component, source, pool, events = self._component()
        req = types.SimpleNamespace(
            last_node=999,  # proves the source pin does not use the Full anchor
            mamba_pool_idx=None,
            mamba_cow_src_index=torch.tensor([11]),
            mamba_needs_clear=True,
        )
        params = types.SimpleNamespace(req=req, cow_mamba=True)
        result = types.SimpleNamespace(best_match_node=source.id)
        sync_events = []

        def sync_device(device):
            state = source.component_data[0].lock_ref
            sync_events.append(("sync", str(device), state))
            events.append(("sync", state))

        with (
            mock.patch.object(torch.cuda, "synchronize", side_effect=sync_device),
            _patch_reclaim(
                lambda tree_cache, allocator, needed: events.append(
                    ("reclaim", source.component_data[0].lock_ref, needed)
                )
            ),
        ):
            self.methods["finalize_match_result_in_cache"](component, params, result)

        self.assertEqual(source.component_data[0].lock_ref, 0)
        self.assertEqual(req.mamba_pool_idx.item(), 4)
        self.assertIsNone(req.mamba_cow_src_index)
        self.assertFalse(req.mamba_needs_clear)
        self.assertEqual(
            [
                e[0]
                for e in events
                if e[0]
                in {"pin", "reclaim", "alloc", "sync", "copy", "unpin"}
            ],
            ["pin", "reclaim", "alloc", "sync", "copy", "sync", "unpin"],
        )
        self.assertEqual(next(e for e in events if e[0] == "alloc"), ("alloc", 1))
        copy = next(e for e in events if e[0] == "copy")
        self.assertEqual(copy, ("copy", 1, [111], [104]))
        self.assertEqual([e[2] for e in sync_events], [1, 1])

    def test_cow_copy_failure_frees_dst_and_unpins_source(self):
        component, source, pool, events = self._component(copy_error=True)
        req = types.SimpleNamespace(
            last_node=source.id,
            mamba_pool_idx=None,
            mamba_cow_src_index=torch.tensor([11]),
            mamba_needs_clear=False,
        )
        params = types.SimpleNamespace(req=req, cow_mamba=True)
        result = types.SimpleNamespace(best_match_node=source.id)
        with mock.patch.object(torch.cuda, "synchronize"):
            with _patch_reclaim(lambda *args, **kwargs: None):
                with self.assertRaisesRegex(RuntimeError, "copy failed"):
                    self.methods["finalize_match_result_in_cache"](component, params, result)
        self.assertIsNone(req.mamba_pool_idx)
        self.assertEqual(pool.mamba_allocator.freed[0].tolist(), [4])
        self.assertEqual(source.component_data[0].lock_ref, 0)
        names = [e[0] for e in events]
        self.assertIn("free", names)
        self.assertLess(names.index("free"), names.index("unpin"))

    def test_compact_validators_reject_pending_nodes_for_both_match_spaces(self):
        component, source, _, _ = self._component(device="cpu")
        source.component_data[0].host_value = torch.tensor([77])
        source.load_back_pending_id = 5
        component.cache.ongoing_load_back = {5: types.SimpleNamespace(node_id=5)}
        component.cache._compact_mamba_pending_tree_loads = {5: (source.id,)}
        for device_only in (False, True):
            validator = self.methods["create_match_validator"](
                component, match_device_only=device_only
            )
            self.assertFalse(validator(source))
        component.cache.ongoing_load_back.clear()
        self.assertTrue(
            self.methods["create_match_validator"](
                component, match_device_only=True
            )(source)
        )

    def test_missing_source_after_pin_raises_and_releases_its_lock(self):
        component, source, _, events = self._component(device="cpu")
        reads = [0]

        def source_value(node_id, component_type):
            reads[0] += 1
            return torch.tensor([11]) if reads[0] == 1 else None

        component.tree_core.get_component_device_value = source_value
        req = types.SimpleNamespace(
            last_node=999,
            mamba_pool_idx=None,
            mamba_cow_src_index=torch.tensor([88]),
            mamba_needs_clear=False,
        )
        params = types.SimpleNamespace(req=req, cow_mamba=True)
        result = types.SimpleNamespace(best_match_node=source.id)
        with self.assertRaisesRegex(RuntimeError, "source changed before copy"):
            self.methods["finalize_match_result_in_cache"](component, params, result)
        self.assertEqual(source.component_data[0].lock_ref, 0)
        self.assertIsNone(req.mamba_pool_idx)
        self.assertIsNone(req.mamba_cow_src_index)
        self.assertFalse(any(e[0] == "alloc" for e in events))
        self.assertFalse(any(e[0] == "copy" for e in events))

    def test_cow_rechecks_pending_marker_after_source_pin_and_raises(self):
        component, source, _, events = self._component(device="cpu")
        source.load_back_pending_id = 6
        component.cache.ongoing_load_back = {6: types.SimpleNamespace(node_id=6)}
        component.cache._compact_mamba_pending_tree_loads = {6: (source.id,)}
        req = types.SimpleNamespace(
            last_node=999,
            mamba_pool_idx=None,
            mamba_cow_src_index=torch.tensor([88]),
            mamba_needs_clear=False,
        )
        params = types.SimpleNamespace(req=req, cow_mamba=True)
        result = types.SimpleNamespace(best_match_node=source.id)
        with self.assertRaisesRegex(RuntimeError, "HiCache load-back is pending"):
            self.methods["finalize_match_result_in_cache"](component, params, result)
        self.assertEqual(source.component_data[0].lock_ref, 0)
        self.assertIsNone(req.mamba_cow_src_index)
        self.assertFalse(any(e[0] == "alloc" for e in events))
        self.assertFalse(any(e[0] == "copy" for e in events))
        names = [e[0] for e in events]
        self.assertLess(names.index("pin"), names.index("unpin"))

    def test_resident_ancestor_remains_matchable_during_direct_request_restore(self):
        component, source, _, events = self._component(device="cpu")
        anchor = types.SimpleNamespace(id=202, parent=source)
        source.parent = types.SimpleNamespace(id=0, parent=None)
        # This marker belongs to Full KV. The Mamba transfer writes only the
        # request slot. An insert-then-match must still find its new checkpoint.
        source.load_back_pending_id = anchor.id
        component.cache.ongoing_load_back = {
            202: types.SimpleNamespace(node_id=anchor.id)
        }
        component.cache._compact_mamba_pending_tree_loads = {202: ()}
        for device_only in (False, True):
            validator = self.methods["create_match_validator"](
                component, match_device_only=device_only
            )
            self.assertTrue(validator(source))
        req = types.SimpleNamespace(
            last_node=999, mamba_pool_idx=torch.tensor(4),
            mamba_cow_src_index=torch.tensor([88]), mamba_needs_clear=False,
        )
        params = types.SimpleNamespace(req=req, cow_mamba=True)
        result = types.SimpleNamespace(best_match_node=source.id)
        returned = self.methods["finalize_match_result_in_cache"](component, params, result)
        self.assertIs(returned, result)
        self.assertEqual(source.component_data[0].lock_ref, 0)
        self.assertEqual(req.mamba_pool_idx.item(), 4)
        self.assertIsNone(req.mamba_cow_src_index)
        self.assertEqual(sum(e[0] == "copy" for e in events), 1)

    def test_host_only_anchor_allows_independent_request_slot_restores(self):
        component, source, _, _ = self._component(device="cpu")
        source.component_data[0].value = None
        source.component_data[0].host_value = torch.tensor([51])
        component.cache.ongoing_load_back = {
            source.id: types.SimpleNamespace(node_id=source.id)
        }
        component.cache._compact_mamba_pending_tree_loads = {source.id: ()}
        self.assertTrue(self.methods["create_match_validator"](component)(source))
        component.cache.ongoing_load_back.clear()
        self.assertTrue(self.methods["create_match_validator"](component)(source))
        self.assertFalse(self.methods["create_match_validator"](
            component, match_device_only=True)(source))

    def test_evicted_checkpoint_requires_a_host_copy_to_match(self):
        component, source, _, _ = self._component(device="cpu")
        source.component_data[0].value = None
        match = self.methods["create_match_validator"](component)
        source.component_data[0].host_value = None
        self.assertFalse(match(source))
        source.component_data[0].host_value = torch.tensor([51])
        self.assertTrue(match(source))

    def test_initial_host_only_match_returns_for_hicache_restore(self):
        component, source, _, events = self._component(device="cpu")
        source.component_data[0].value = None
        source.component_data[0].host_value = torch.tensor([51])
        req = types.SimpleNamespace(
            mamba_pool_idx=None,
            mamba_cow_src_index=None,
            mamba_needs_clear=False,
        )
        params = types.SimpleNamespace(req=req, cow_mamba=True)
        result = types.SimpleNamespace(best_match_node=source.id)
        returned = self.methods["finalize_match_result_in_cache"](
            component, params, result
        )
        self.assertIs(returned, result)
        self.assertIsNone(req.mamba_pool_idx)
        self.assertEqual(source.component_data[0].lock_ref, 0)
        self.assertFalse(any(e[0] == "pin" for e in events))
        self.assertFalse(any(e[0] == "alloc" for e in events))

    def test_host_request_load_skips_radix_device_restore(self):
        component, source, pool, _ = self._component(device="cpu")
        source.component_data[0].value = None
        host = torch.tensor([51])
        source.component_data[0].host_value = host
        request_dst = torch.tensor([8])
        request_transfers = self.methods["build_hicache_transfers"](
            component,
            source,
            CacheTransferPhase.LOAD_BACK,
            mamba_pool_idx=request_dst,
        )
        self.assertEqual(len(request_transfers), 1)
        self.assertIsNone(getattr(request_transfers[0], "nodes_to_load", None))
        self.assertTrue(torch.equal(request_transfers[0].host_indices, host))
        self.assertEqual(request_transfers[0].device_indices.tolist(), [[8]])
        # Model the PoolTransfer H2D contract: the request row is filled from
        # the host checkpoint, while the tree's host slot stays intact.
        host_state = {51: b"cached-state"}
        active_state = {8: b"old-active-state"}
        host_slot = request_transfers[0].host_indices.item()
        active_slot = request_transfers[0].device_indices.item()
        active_state[active_slot] = host_state[host_slot]
        self.assertEqual(active_state[8], b"cached-state")
        self.assertEqual(host_state[51], b"cached-state")

        node_transfers = self.methods["build_hicache_transfers"](
            component, source, CacheTransferPhase.LOAD_BACK
        )
        self.assertEqual(node_transfers[0].nodes_to_load, [source.id])
        self.assertIsNone(getattr(node_transfers[0], "device_indices", None))

    def test_prepare_load_back_keeps_restored_active_slot_and_clears_stale_flags(self):
        component, source, _, _ = self._component(device="cpu")
        source.component_data[0].value = None
        source.component_data[0].host_value = torch.tensor([51])
        req = types.SimpleNamespace(
            mamba_pool_idx=None,
            mamba_needs_clear=True,
            mamba_cow_src_index=torch.tensor([99]),
        )
        with _patch_reclaim(lambda *args, **kwargs: None):
            prep = self.methods["prepare_load_back"](component, source.id, req=req)
        self.assertEqual(req.mamba_pool_idx.item(), 4)
        self.assertEqual(prep.allocated_mamba_slot.tolist(), [4])
        self.assertFalse(req.mamba_needs_clear)
        self.assertIsNone(req.mamba_cow_src_index)

    def test_host_restore_drains_local_writes_before_slot_allocation(self):
        component, source, _, events = self._component(device="cpu", available=0)
        source.component_data[0].value = None
        source.component_data[0].host_value = torch.tensor([51])
        req = types.SimpleNamespace(mamba_pool_idx=None)
        with _patch_reclaim(
            lambda tree_cache, allocator, needed: events.append(("reclaim", needed))
        ):
            prep = self.methods["prepare_load_back"](component, source.id, req=req)
        self.assertEqual(prep.allocated_mamba_slot.tolist(), [4])
        names = [e[0] for e in events]
        self.assertLess(names.index("reclaim"), names.index("alloc"))

    def test_flag_off_keeps_original_two_transfer_loadback(self):
        component, source, _, _ = self._component(device="cpu", compact=False)
        source.component_data[0].value = None
        source.component_data[0].host_value = torch.tensor([51])
        transfers = self.methods["build_hicache_transfers"](
            component,
            source,
            CacheTransferPhase.LOAD_BACK,
            mamba_pool_idx=torch.tensor([8]),
        )
        self.assertEqual(len(transfers), 2)
        self.assertEqual(transfers[0].nodes_to_load, [source.id])
        self.assertEqual(transfers[1].device_indices.tolist(), [[8]])

    def test_commit_only_publishes_explicit_node_restore(self):
        component, source, _, _ = self._component(device="cpu")
        source.component_data[0].value = None
        component.cache.mamba_refresh_on_unlock = False
        component.tree_core.lru_lists[ComponentType.MAMBA].inserted = []
        direct = PoolTransfer(
            name=PoolName.MAMBA,
            device_indices=torch.tensor([8]),
            nodes_to_load=None,
        )
        self.methods["commit_hicache_transfer"](
            component,
            source,
            CacheTransferPhase.LOAD_BACK,
            [direct],
            cache_actions=[],
        )
        self.assertIsNone(source.component_data[0].value)
        self.assertEqual(component.tree_core.component_evictable_size_[0], 1)

        node_restore = PoolTransfer(
            name=PoolName.MAMBA,
            device_indices=torch.tensor([9]),
            nodes_to_load=[source.id],
        )
        self.methods["commit_hicache_transfer"](
            component,
            source,
            CacheTransferPhase.LOAD_BACK,
            [node_restore],
            cache_actions=[],
        )
        self.assertEqual(source.component_data[0].value.tolist(), [9])
        self.assertEqual(component.tree_core.component_evictable_size_[0], 2)


if __name__ == "__main__":
    unittest.main()
