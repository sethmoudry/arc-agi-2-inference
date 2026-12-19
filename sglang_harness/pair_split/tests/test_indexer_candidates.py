"""CPU tests for the phase-2 packed QSA candidate path."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "patch/files/sglang/srt/layers/attention/qsa/dcp_indexer.py"
SPEC = importlib.util.spec_from_file_location("sglang_sglang_pair_split_dcp_indexer", MODULE)
indexer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(indexer)


def _dense_topk(scores: torch.Tensor, ids: torch.Tensor, valid: torch.Tensor, topk: int):
    results = []
    for row in range(scores.shape[0]):
        candidates = [
            (float(scores[row, col]), int(ids[row, col]))
            for col in range(scores.shape[1])
            if bool(valid[row, col]) and torch.isfinite(scores[row, col])
        ]
        candidates.sort(key=lambda pair: (-max(pair[0], 0.0), pair[1]))
        results.append([group_id for _, group_id in candidates[:topk]])
    return results


class PairGroup:
    world_size = 2

    def all_gather(self, tensor, dim):
        gathered = [torch.empty_like(tensor) for _ in range(2)]
        dist.all_gather(gathered, tensor)
        return torch.cat(gathered, dim=dim)


def _gloo_worker(rank, init_file, result_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        # Both ranks score distinct global group IDs. Equal scores test the
        # global ID tie break after the real two-rank candidate exchange.
        ids = torch.arange(rank, 32, 2, dtype=torch.int64)
        scores = torch.tensor(
            [[float((group_id * 7) % 5) for group_id in ids.tolist()]],
            dtype=torch.float32,
        )
        visible = torch.ones_like(scores, dtype=torch.bool)
        local = indexer.local_candidates(scores, ids, visible, topk=8)
        merged = indexer.gather_candidates(PairGroup(), local, topk=8)
        torch.save(merged, Path(result_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


class IndexerCandidateTests(unittest.TestCase):
    def test_pack_orders_score_descending_then_group_id_ascending(self):
        scores = torch.tensor([[1.0, 2.0, 2.0, 0.5]], dtype=torch.float32)
        ids = torch.tensor([[9, 17, 3, 0]], dtype=torch.int64)
        packed = indexer.pack_candidates(scores, ids)
        self.assertEqual(indexer.merge_candidates(packed, 4).tolist(), [[3, 17, 9, 0]])

    def test_pack_normalizes_signed_zero_and_invalid_scores(self):
        scores = torch.tensor(
            [[-0.0, 0.0, float("nan"), float("inf"), -1.0]], dtype=torch.float32
        )
        ids = torch.tensor([[8, 2, 1, 0, 3]], dtype=torch.int64)
        packed = indexer.pack_candidates(scores, ids)
        self.assertEqual(int(packed[0, 0]), int(packed[0, 1]) - (8 - 2))
        self.assertEqual(packed[0, 2:].tolist(), [-1, -1, -1])
        self.assertEqual(indexer.merge_candidates(packed, 5).tolist(), [[2, 8, -1, -1, -1]])

    def test_local_candidates_match_dense_reference_with_visibility_and_ties(self):
        scores = torch.tensor(
            [[3.0, 3.0, -2.0, 1.0, float("nan"), 0.0],
             [0.0, 2.0, 2.0, 2.0, float("inf"), -1.0]],
            dtype=torch.float32,
        )
        ids = torch.tensor([22, 8, 3, 17, 10, 1], dtype=torch.int64)
        visible = torch.tensor(
            [[True, True, True, False, True, True],
             [False, True, True, True, True, True]],
            dtype=torch.bool,
        )
        packed = indexer.local_candidates(scores, ids, visible, topk=5)
        actual = indexer.merge_candidates(packed, 5).tolist()
        expected = _dense_topk(scores, ids.expand_as(scores), visible, 5)
        self.assertEqual(actual, [row + [-1] * (5 - len(row)) for row in expected])

    def test_empty_and_short_rows_keep_fixed_width_padding(self):
        scores = torch.tensor([[float("nan"), float("inf")], [-4.0, -2.0]])
        ids = torch.tensor([10, 11], dtype=torch.int64)
        visible = torch.ones_like(scores, dtype=torch.bool)
        packed = indexer.local_candidates(scores, ids, visible, topk=4)
        self.assertEqual(tuple(packed.shape), (2, 4))
        self.assertEqual(indexer.merge_candidates(packed, 4).tolist(), [[-1] * 4, [10, 11, -1, -1]])

    def test_merge_of_local_topk_matches_full_dense_topk(self):
        gen = torch.Generator().manual_seed(529)
        ids = torch.arange(1024, dtype=torch.int64)
        scores = torch.randint(0, 7, (3, 1024), generator=gen).float()
        visible = torch.rand((3, 1024), generator=gen) > 0.17
        left = indexer.local_candidates(scores[:, ::2], ids[::2], visible[:, ::2], topk=512)
        right = indexer.local_candidates(scores[:, 1::2], ids[1::2], visible[:, 1::2], topk=512)
        merged = indexer.merge_candidates(torch.cat((left, right), dim=1), 512)
        expected = _dense_topk(scores, ids.expand_as(scores), visible, 512)
        self.assertEqual(merged.tolist(), [row + [-1] * (512 - len(row)) for row in expected])

    def test_real_two_rank_gloo_all_gather_then_merge(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            init_file = str(Path(temp_dir) / "gloo_init")
            mp.spawn(_gloo_worker, args=(init_file, temp_dir), nprocs=2, join=True)
            outputs = [torch.load(Path(temp_dir) / f"rank{rank}.pt", weights_only=True) for rank in range(2)]
        self.assertTrue(torch.equal(outputs[0], outputs[1]))
        ids = list(range(32))
        scores = [float((group_id * 7) % 5) for group_id in ids]
        expected = sorted(ids, key=lambda group_id: (-scores[group_id], group_id))[:8]
        self.assertEqual(outputs[0].tolist(), [expected])


if __name__ == "__main__":
    unittest.main()
