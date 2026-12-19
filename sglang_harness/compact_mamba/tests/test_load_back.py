"""CPU tests for the real UnifiedRadixCache load-back method."""
from collections import namedtuple
from types import SimpleNamespace as NS
import unittest

import torch

try:
    from .source_helpers import function
except ImportError:  # unittest discovery can import this file outside a package.
    from source_helpers import function


SOURCE = "mem_cache/unified_radix_cache.py"


class ComponentType:
    FULL = "full"
    MAMBA = "mamba"


class CacheTransferPhase:
    LOAD_BACK = "load_back"


class PoolName:
    MAMBA = "mamba"


class EvictParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


OngoingLoadBack = namedtuple(
    "OngoingLoadBack", ("node_id", "lock_params", "host_lock_params")
)


def _load_method():
    namespace = {
        "torch": torch,
        "ComponentType": ComponentType,
        "CacheTransferPhase": CacheTransferPhase,
        "PoolName": PoolName,
        "EvictParams": EvictParams,
        "_OngoingLoadBack": OngoingLoadBack,
        "compact_mamba_enabled": lambda: True,
    }
    return function(SOURCE, "_load_back_transfers", namespace, "UnifiedRadixCache"), namespace


def _cache(mamba_transfer, *, device_indices=(501,)):
    kv_transfer = NS(host_indices=[11, 12, 13], nodes_to_load=("full-ancestor-a", "full-ancestor-b"))
    comp_xfers = {ComponentType.MAMBA: [mamba_transfer]}
    committed = []
    loaded = []
    cache = NS()
    cache.tree_core = NS(
        build_load_back_spec=lambda node_id, req=None: (kv_transfer, comp_xfers),
        commit_load_back=lambda node_id, indices, kv, components: committed.append(
            (node_id, indices, kv, components)
        ) or [],
    )
    cache._build_sidecar_transfers = lambda phase, kv, comp: []
    cache.load_back_threshold = 1
    cache._component_available_size = lambda component: 100
    cache.evict_for_alloc = lambda params: (_ for _ in ()).throw(AssertionError("unexpected eviction"))
    def load(**kwargs):
        loaded.append(kwargs)
        if callable(device_indices):
            return device_indices(len(loaded))
        return device_indices

    cache.cache_controller = NS(load=load)
    cache.dec_lock_ref = lambda node_id, params: None
    cache.dec_host_lock_ref = lambda node_id, params: None
    cache._apply_cache_actions = lambda actions: None
    cache.inc_lock_ref = lambda node_id: NS(to_dec_params=lambda: ("device-lock", node_id))
    cache.ongoing_load_back = {}
    cache._compact_mamba_pending_tree_loads = {}
    cache._compact_mamba_load_back_queue = {}
    lock_number = [0]

    def inc_lock_ref(node_id):
        lock_number[0] += 1
        return NS(to_dec_params=lambda: ("device-lock", lock_number[0]))

    cache.inc_lock_ref = inc_lock_ref
    return cache, kv_transfer, committed, loaded


class LoadBackMambaPendingTests(unittest.TestCase):
    def setUp(self):
        self.method, self.namespace = _load_method()

    def call(self, cache, node_id="anchor", req=None, *, host_params="host-lock", ancestor_params="ancestor-lock"):
        return self.method(
            cache,
            node_id=node_id,
            mem_quota=None,
            req=req,
            result=NS(delta=0),
            ancestor_lock_params=ancestor_params,
            host_anchor_params=host_params,
        )

    def test_records_only_exact_mamba_tree_destinations(self):
        mamba_transfer = NS(nodes_to_load=("mamba-child", "mamba-anchor"), host_indices=[71, 72])
        cache, kv_transfer, committed, loaded = _cache(mamba_transfer)

        self.assertTrue(self.call(cache))

        self.assertEqual(cache._compact_mamba_pending_tree_loads["anchor"], ("mamba-child", "mamba-anchor"))
        self.assertNotIn("full-ancestor-a", cache._compact_mamba_pending_tree_loads["anchor"])
        self.assertNotIn("full-ancestor-b", cache._compact_mamba_pending_tree_loads["anchor"])
        self.assertEqual(tuple(cache.ongoing_load_back), ("anchor",))
        self.assertEqual(len(committed), 1)
        self.assertEqual(len(loaded), 1)

    def test_direct_request_transfer_with_none_nodes_records_empty_destinations(self):
        direct_transfer = NS(nodes_to_load=None, host_indices=[71])
        cache, _kv_transfer, _committed, _loaded = _cache(direct_transfer)

        self.assertTrue(self.call(cache, req=NS(request_id="direct-request")))

        self.assertEqual(cache._compact_mamba_pending_tree_loads["anchor"], ())
        self.assertEqual(tuple(cache.ongoing_load_back), ("anchor",))

    def test_failed_controller_load_does_not_record_or_register(self):
        mamba_transfer = NS(nodes_to_load=("mamba-child",), host_indices=[71])
        cache, _kv_transfer, committed, loaded = _cache(mamba_transfer, device_indices=None)

        self.assertFalse(self.call(cache))

        self.assertEqual(cache._compact_mamba_pending_tree_loads, {})
        self.assertEqual(cache.ongoing_load_back, {})
        self.assertEqual(committed, [])
        self.assertEqual(len(loaded), 1)

    def test_same_anchor_loads_queue_and_duplicate_ack_releases_each_once(self):
        first_xfer = NS(nodes_to_load=("mamba-dest-1",), host_indices=[71])
        second_xfer = NS(nodes_to_load=("mamba-dest-2",), host_indices=[72])
        cache, _kv_transfer, _committed, _loaded = _cache(
            first_xfer, device_indices=lambda call: (500 + call,)
        )
        self.assertTrue(self.call(cache, host_params="host-lock-1"))
        cache.tree_core.build_load_back_spec = lambda node_id, req=None: (
            NS(host_indices=[13], nodes_to_load=("full-kv-ancestor",)),
            {ComponentType.MAMBA: [second_xfer]},
        )

        self.assertTrue(self.call(cache, host_params="host-lock-2"))

        first = cache.ongoing_load_back["anchor"]
        self.assertEqual(first, OngoingLoadBack("anchor", ("device-lock", 1), "host-lock-1"))
        self.assertEqual(cache._compact_mamba_load_back_queue["anchor"], [
            OngoingLoadBack("anchor", ("device-lock", 2), "host-lock-2")
        ])
        self.assertEqual(
            cache._compact_mamba_pending_tree_loads["anchor"],
            ("mamba-dest-1", "mamba-dest-2"),
        )

        ack = NS(
            node_ids=["anchor", "anchor"],
            finish_event=NS(synchronize=lambda: None),
            num_tokens_by_pool={},
            num_bytes=0,
            timing_enabled=False,
        )
        cache.cache_controller.ack_load_queue = [ack]
        releases = []
        snapshots = []

        def dec_lock_ref(node_id, params):
            releases.append(("device", node_id, params))
            snapshots.append(tuple(cache._compact_mamba_pending_tree_loads.get(node_id, ())))

        def dec_host_lock_ref(node_id, params):
            releases.append(("host", node_id, params))

        cache.dec_lock_ref = dec_lock_ref
        cache.dec_host_lock_ref = dec_host_lock_ref
        cache.buffer_pipeline = None
        cache.metrics_collector = None
        finished = []
        cache.tree_core.finish_load_back = lambda node: finished.append(node)
        namespace = self.namespace
        namespace["torch"] = torch
        namespace["Optional"] = __import__("typing").Optional
        loading_check = function(
            SOURCE, "loading_check", namespace, "UnifiedRadixCache"
        )

        loading_check(cache, finish_count=1)

        self.assertEqual(releases, [
            ("device", "anchor", ("device-lock", 1)),
            ("host", "anchor", "host-lock-1"),
            ("device", "anchor", ("device-lock", 2)),
            ("host", "anchor", "host-lock-2"),
        ])
        self.assertEqual(finished, ["anchor", "anchor"])
        self.assertEqual(snapshots[0], ("mamba-dest-1", "mamba-dest-2"))
        self.assertEqual(cache.ongoing_load_back, {})
        self.assertEqual(cache._compact_mamba_load_back_queue, {})
        self.assertEqual(cache._compact_mamba_pending_tree_loads, {})


if __name__ == "__main__":
    unittest.main()
