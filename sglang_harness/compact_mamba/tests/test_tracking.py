import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

try:
    from .source_helpers import function
except ImportError:  # unittest discover imports test modules without a package.
    from source_helpers import function


class CompactTrackingTests(unittest.TestCase):
    def setUp(self):
        self.enabled = True
        self.calls = []
        namespace = {
            "torch": torch,
            "compact_mamba_enabled": lambda: self.enabled,
            "envs": NS(SGLANG_TEST_MAMBA_LAZY_ALLOC_FAIL=NS(get=lambda: False)),
        }
        namespace["mamba_lazy_spec_in_window"] = function(
            "managers/schedule_batch.py", "mamba_lazy_spec_in_window", namespace
        )
        self.prepare_decode = function("managers/schedule_batch.py", "mamba_lazy_prealloc_at_boundary", namespace, "ScheduleBatch")
        self.prepare_spec = function("managers/schedule_batch.py", "mamba_lazy_spec_prepare", namespace, "ScheduleBatch")
        self.post_spec = function(
            "managers/scheduler_components/batch_result_processor.py", "_mamba_lazy_spec_update",
            {"mamba_lazy_spec_in_window": namespace["mamba_lazy_spec_in_window"],
             "mamba_track_grid": lambda page: 64,
             "max_speculative_num_draft_tokens": lambda: 3},
            "SchedulerBatchResultProcessor", dependency=True,
        )

    def batch(self, count=32):
        slots = iter(range(2 * count + 1, 3 * count + 1))
        def alloc(n):
            self.calls.append(("alloc", n))
            return torch.tensor([next(slots)], dtype=torch.int64)
        def update(req, index, value):
            req.mamba_ping_pong_track_buffer[index] = value
        pool = NS(mamba_allocator=NS(alloc=alloc, free=lambda x: self.calls.append(("free", x.tolist()))),
                  set_mamba_ping_pong_slot=update)
        requests = [NS(mamba_pool_idx=torch.tensor(2*i+1),
                       mamba_ping_pong_track_buffer=torch.tensor([2*i+2, -1]),
                       mamba_next_track_idx=0, mamba_last_track_idx=0,
                       mamba_last_track_seqlen=0, kv_committed_len=63,
                       mamba_lazy_is_insert=True, finished=lambda: False)
                    for i in range(count)]
        return NS(reqs=requests, req_to_token_pool=pool,
                  seq_lens_cpu=torch.full((count,), 64, dtype=torch.int64))

    def test_decode_boundary_uses_no_third_slot_at_full_32_request_capacity(self):
        batch = self.batch()
        self.prepare_decode(batch, 64)
        self.assertEqual(self.calls, [])
        self.assertTrue(all(r.mamba_last_track_seqlen is None for r in batch.reqs))
        self.assertTrue(all(r.mamba_ping_pong_track_buffer.tolist() == [2*i+2, -1]
                            for i, r in enumerate(batch.reqs)))

    def test_mtp_crossing_rejection_and_finish_use_existing_inplace_guards(self):
        batch = self.batch()
        self.prepare_spec(batch, 64, 3)
        self.assertEqual(self.calls, [])
        self.assertEqual(batch.mamba_lazy_spec_track_positions_cpu, [0] * 32)
        processor = NS(tree_cache=NS(page_size=64))
        for i, req in enumerate(batch.reqs):
            self.post_spec(processor, req, batch, i, crossed=(i % 2 == 0), track_seqlen=64)
            self.assertEqual(req.mamba_last_track_seqlen, 64 if i % 2 == 0 else None)
            self.assertEqual(req.mamba_ping_pong_track_buffer.tolist(), [2*i+2, -1])
        req = batch.reqs[0]
        req.finished = lambda: True
        self.post_spec(processor, req, batch, 0, crossed=True, track_seqlen=64)
        self.assertFalse(req.mamba_lazy_is_insert)
        req = batch.reqs[1]
        req.finished = lambda: True
        self.post_spec(processor, req, batch, 1, crossed=False, track_seqlen=64)
        self.assertFalse(req.mamba_lazy_is_insert)  # next in-flight verify can overwrite keep

    def test_flag_off_retains_temporary_decode_and_spec_allocations(self):
        self.enabled = False
        for prepare in (lambda b: self.prepare_decode(b, 64),
                        lambda b: self.prepare_spec(b, 64, 3)):
            self.calls.clear()
            batch = self.batch(1)
            prepare(batch)
            self.assertEqual(self.calls, [("alloc", 1)])
            self.assertEqual(batch.reqs[0].mamba_ping_pong_track_buffer.tolist(), [2, 3])


if __name__ == "__main__":
    unittest.main()
