"""CPU tests of the shipped slot/attention/merge implementation."""

from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
QSA = ROOT / "patch/files/sglang/srt/layers/attention/qsa"
spec = importlib.util.spec_from_file_location("sglang_pair_split_dcp", QSA / "dcp.py")
dcp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dcp)


def backend_class(patched=True):
    """Load the actual class with import-only GPU dependencies replaced.

    All executed method bodies are the shipped source. This avoids importing
    a CUDA-only SGLang package into the Mac's CPU Python.
    """
    source = ROOT / ("patch/files" if patched else "tests/fixtures/base") / "sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QwenSparseAttnBackend")
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    namespace = {"AttentionBackend": object, "torch": torch, "F": torch.nn.functional}
    # Reference attention is loaded from the sealed baseline for flag-off tests.
    kernel_path = ROOT / "tests/fixtures/base/sglang/srt/layers/attention/qsa/kernel.py"
    kernel_tree = ast.parse(kernel_path.read_text())
    reference_nodes = [n for n in kernel_tree.body if isinstance(n, ast.FunctionDef)
                       and n.name in ("qsa_sparse_attention", "qsa_sparse_attention_reference")]
    reference_module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *reference_nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(reference_module), str(kernel_path), "exec"), namespace)
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    namespace[node.name]._test_namespace = namespace
    return namespace[node.name]


class DCPGroupCPU:
    world_size = 2

    def all_gather(self, q, dim):
        parts = [torch.empty_like(q) for _ in range(2)]
        dist.all_gather(parts, q)
        return torch.cat(parts, dim=dim)

    def all_to_all_single(self, out, inp):
        dist.all_to_all_single(out, inp)


def gloo_worker(rank, init_file, result_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=2)
    try:
        sys.modules["sglang.srt.layers.attention.qsa.dcp"] = dcp
        cls = backend_class()
        backend = cls.__new__(cls)
        backend._qsa_dcp_size = 2
        backend._qsa_dcp_rank = rank
        backend._qsa_dcp_group = DCPGroupCPU()
        gen = torch.Generator().manual_seed(529)
        # Two requests have different, non-monotonic physical page placement.
        mapping = torch.tensor([[64 + i for i in range(8)], [192 + i for i in range(8)]], dtype=torch.int32)
        full_k = torch.randn((256, 1, 256), generator=gen)
        full_v = torch.randn((256, 1, 256), generator=gen)
        local_k = full_k[rank::2].clone()
        local_v = full_v[rank::2].clone()
        backend.token_to_kv_pool = types.SimpleNamespace(
            get_key_buffer=lambda _: local_k, get_value_buffer=lambda _: local_v,
        )
        backend.req_to_token_pool = types.SimpleNamespace(req_to_token=mapping)
        layer = types.SimpleNamespace(layer_id=0, scaling=256 ** -0.5, tp_q_head_num=6, head_dim=256)
        errors = []
        for mode in ("decode", "target_verify", "chunk_prefix"):
            row_to_batch = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.int32)
            row_requests = torch.tensor([0, 1], dtype=torch.int32)
            lengths = torch.tensor([8, 7], dtype=torch.int32)
            selected = torch.tensor([[0, 1, 2, 3, -1, -1], [0, 2, 4, 6, -1, -1],
                                     [1, 3, 5, 7, -1, -1], [0, -1, 2, -1, 4, 6],
                                     [-1, -1, -1, -1, -1, -1], [7, 6, 5, 4, 3, 2]], dtype=torch.int32)
            q_all = torch.randn((2, 6, 6, 256), generator=gen)
            metadata = types.SimpleNamespace(
                row_req_pool_indices=row_requests, sequence_lengths=lengths,
                token_to_batch_idx=row_to_batch, is_cuda_graph=False,
            )
            backend._resolve_metadata = lambda _: metadata
            q = q_all[rank].clone()
            forward_mode = types.SimpleNamespace(
                is_target_verify=lambda: mode == "target_verify",
                is_draft_extend_v2=lambda: False,
            )
            batch = types.SimpleNamespace(forward_mode=forward_mode)
            if mode == "decode":
                actual = backend.forward_decode(q, None, None, layer, batch,
                                                save_kv_cache=False, topk_indices=selected).reshape_as(q)
            else:
                actual = backend.forward_extend(q, None, None, layer, batch,
                                                save_kv_cache=False, topk_indices=selected).reshape_as(q)
            virtual = mapping[row_requests[row_to_batch].long()[:, None], selected.clamp(0, 7).long()]
            valid = (selected >= 0) & (selected < lengths[row_to_batch, None])
            virtual = torch.where(valid, virtual, -1)
            expected, _ = dcp.sparse_attention_lse_reference(q, full_k, full_v, virtual, layer.scaling)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            errors.append(float((actual - expected).abs().max()))
        Path(result_dir, f"rank{rank}.txt").write_text(str(max(errors)))
    finally:
        dist.destroy_process_group()


class DCPMathTests(unittest.TestCase):
    def test_exact_switch(self):
        for value in (None, "", "0", "true", "yes", "01", "1"):
            with patch.dict(os.environ, {}, clear=False):
                if value is None:
                    os.environ.pop("SGLANG_QSA_DCP", None)
                else:
                    os.environ["SGLANG_QSA_DCP"] = value
                self.assertEqual(dcp.qsa_dcp_requested(), value == "1")

    def test_page_slot_ownership_and_masked_write(self):
        rng = random.Random(529)
        pages = rng.sample(range(1, 40), 16)
        slots = torch.tensor([p * 64 + off for p in pages for off in range(64)])
        keys = torch.arange(slots.numel() * 3).reshape(-1, 1, 3).float()
        values = -keys
        for rank in (0, 1):
            physical, mask = dcp.remap_write_slots(slots, rank)
            self.assertEqual(physical[mask].unique().numel(), mask.sum())
            self.assertTrue(torch.equal(slots[mask] % 2, torch.full_like(slots[mask], rank)))
            self.assertTrue(torch.equal(physical[mask] // 32, slots[mask] // 64))
            cache_k = torch.full((40 * 32, 1, 3), -999.0)
            cache_v = cache_k.clone()
            cache_k[physical[mask]] = keys[mask]
            cache_v[physical[mask]] = values[mask]
            torch.testing.assert_close(cache_k[physical[mask]], keys[mask])
            torch.testing.assert_close(cache_v[physical[mask]], values[mask])

    def test_mrope_positions_cannot_change_write_mask(self):
        slots = torch.tensor([-1, 0, 64, 65, 71, 130, 131])
        mrope = torch.tensor([[9] * 7, [2, 8, 5, 1, 8, 4, 3], [6] * 7])
        self.assertEqual(mrope.shape, (3, 7))
        signature = tuple(__import__("inspect").signature(dcp.remap_write_slots).parameters)
        self.assertEqual(signature, ("slots", "rank"))
        for rank in (0, 1):
            physical, mask = dcp.remap_write_slots(slots, rank)
            torch.testing.assert_close(mask, (slots > 0) & (slots % 2 == rank))
            self.assertTrue((physical >= 0).all())
            self.assertFalse(mask[:2].any())

    def test_selection_keeps_holes_width_counts_and_tail(self):
        mapping = torch.tensor([[128, 129, 192, 193, 64, 65], [256, 257, 320, 321, 384, 385]])
        indices = torch.tensor([[0, 1, -1, 4, 5, 8], [5, 3, 4, 0, -1, -1]])
        requests = torch.tensor([0, 1])
        lengths = torch.tensor([6, 5])
        for rank in (0, 1):
            slots, counts, cu_k = dcp.local_selected_slots(indices, mapping, requests, lengths, rank)
            self.assertEqual(slots.shape, indices.shape)
            torch.testing.assert_close(counts, (slots >= 0).sum(1).to(torch.int32))
            torch.testing.assert_close(cu_k[1:] - cu_k[:-1], counts)
            self.assertEqual(int(cu_k[0]), 0)
            for row in range(2):
                for col in range(6):
                    logical = int(indices[row, col])
                    want = -1
                    if 0 <= logical < int(lengths[row]):
                        virtual = int(mapping[requests[row], logical])
                        if virtual > 0 and virtual % 2 == rank:
                            want = virtual // 2
                    self.assertEqual(int(slots[row, col]), want)

    def test_random_split_attention_and_empty_shards(self):
        for seed in range(12):
            generator = torch.Generator().manual_seed(seed)
            q = torch.randn((7, 12, 16), generator=generator)
            k = torch.randn((96, 1, 16), generator=generator)
            v = torch.randn((96, 1, 16), generator=generator)
            selected = torch.stack([torch.randperm(80, generator=generator)[:23] + 16 for _ in range(7)])
            selected[0] = -1  # both shards empty
            selected[1] = torch.arange(16, 62, 2)  # one shard empty
            outputs, lses = [], []
            for rank in (0, 1):
                local = torch.where((selected >= 0) & (selected % 2 == rank), selected // 2, -1)
                output, lse = dcp.sparse_attention_lse_reference(q, k[rank::2], v[rank::2], local, 0.25)
                outputs.append(output)
                lses.append(lse)
            actual, actual_lse = dcp.merge_partial_states(torch.stack(outputs), torch.stack(lses))
            expected, expected_lse = dcp.sparse_attention_lse_reference(q, k, v, selected, 0.25)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(actual_lse, expected_lse, rtol=1e-5, atol=1e-5)
            self.assertTrue(torch.isfinite(actual).all())

    def test_graph_buffer_shapes_and_contiguous_a2a(self):
        for rows in (1, 3, 24, 32, 96, 512):
            shape = dcp.a2a_buffer_shape(rows, 6, 256)
            self.assertEqual(shape, (2, rows, 6, 257))
            allocation = torch.empty(shape, dtype=torch.float32)
            self.assertTrue(allocation.is_contiguous())
            self.assertEqual(allocation.reshape(-1).data_ptr(), allocation.data_ptr())

    def test_actual_backend_masked_writer(self):
        cls = backend_class()
        for rank in (0, 1):
            backend = cls.__new__(cls)
            backend._qsa_dcp_rank = rank
            got = []
            backend.token_to_kv_pool = types.SimpleNamespace(set_kv_buffer=lambda *a, **kw: got.append((a, kw)))
            sys.modules["sglang.srt.layers.attention.qsa.dcp"] = dcp
            virtual = torch.tensor([0, 64, 65, 66, 67])
            k, v = torch.randn(5, 1, 4), torch.randn(5, 1, 4)
            backend._set_qsa_dcp_kv_buffer("layer", virtual, k, v)
            (args, kwargs), = got
            physical, mask = dcp.remap_write_slots(virtual, rank)
            torch.testing.assert_close(args[1], physical)
            torch.testing.assert_close(kwargs["dcp_kv_mask"], mask)
            self.assertIs(args[2], k)
            self.assertIs(args[3], v)

    def test_plain_fp8_pool_getter_returns_typed_view(self):
        path = ROOT / "tests/fixtures/base/sglang/srt/mem_cache/memory_pool.py"
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MHATokenToKVPool")
        node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_get_key_buffer")
        namespace = {"torch": torch}
        module = ast.Module(body=[node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
        raw = torch.arange(64, dtype=torch.uint8).reshape(8, 1, 8)
        pool = types.SimpleNamespace(start_layer=0, is_quantized_kv_cache=False,
                                     store_dtype=torch.uint8, dtype=torch.float8_e4m3fn,
                                     k_buffer=[raw])
        typed = namespace["_get_key_buffer"](pool, 0)
        self.assertEqual(typed.dtype, torch.float8_e4m3fn)
        self.assertEqual(typed.data_ptr(), raw.data_ptr())

    def test_actual_graph_state_fixed_selection_shapes(self):
        cls = backend_class()
        cls._test_namespace["math"] = __import__("math")
        original_zeros = torch.zeros
        def cpu_zeros(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return original_zeros(*args, **kwargs)
        for dcp_size in (1, 2):
            backend = cls.__new__(cls)
            backend.device = "cpu"
            backend.max_context_len = 8192
            backend.compress_ratio = 4
            backend._qsa_dcp_size = dcp_size
            backend._graph_dcp_token_slots = None
            backend.token_to_kv_pool = types.SimpleNamespace(
                qsa_compressed_page_size=16, qsa_token_topk=2048,
            )
            with patch.object(torch, "zeros", cpu_zeros):
                backend.init_cuda_graph_state(32, 96)
            self.assertEqual(backend._graph_fa2_valid_counts.shape, (96,))
            self.assertEqual(backend._graph_fa2_cu_seqlens_k.shape, (97,))
            self.assertEqual(backend._graph_row_req_pool_indices.shape, (96,))
            if dcp_size == 2:
                self.assertEqual(backend._graph_dcp_token_slots.shape, (96, 2051))
                self.assertTrue((backend._graph_dcp_token_slots == -1).all())
            else:
                self.assertIsNone(backend._graph_dcp_token_slots)

    def test_flag_off_eager_backend_equals_sealed_runtime(self):
        torch.manual_seed(530)
        old_cls, new_cls = backend_class(False), backend_class(True)
        q = torch.randn(3, 6, 16)
        k, v = torch.randn(64, 1, 16), torch.randn(64, 1, 16)
        selected = torch.tensor([[0, 1, 2, -1], [4, 3, 2, 1], [-1, -1, -1, -1]])
        metadata = types.SimpleNamespace(
            token_to_batch_idx=torch.tensor([0, 1, 2]),
            sequence_lengths=torch.tensor([8, 8, 8]),
            token_slot_table=torch.tensor([[8+i for i in range(8)], [24+i for i in range(8)], [40+i for i in range(8)]]),
        )
        layer = types.SimpleNamespace(layer_id=0, scaling=0.25, tp_q_head_num=6, head_dim=16)
        mode = types.SimpleNamespace(is_target_verify=lambda: False, is_draft_extend_v2=lambda: False)
        batch = types.SimpleNamespace(out_cache_loc=torch.tensor([56, 57, 58]), forward_mode=mode)
        results = []
        for cls in (old_cls, new_cls):
            b = cls.__new__(cls)
            b._qsa_dcp_size = 1
            writes = []
            b.token_to_kv_pool = types.SimpleNamespace(
                set_kv_buffer=lambda *args, **kwargs: writes.append((args, kwargs)),
                get_key_buffer=lambda _: k, get_value_buffer=lambda _: v,
            )
            b._resolve_metadata = lambda _: metadata
            decode = b.forward_decode(q, k[:3], v[:3], layer, batch, topk_indices=selected)
            extend = b.forward_extend(q, k[:3], v[:3], layer, batch, topk_indices=selected)
            results.append((decode, extend, writes))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
        torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
        for old, new in zip(results[0][2], results[1][2]):
            self.assertEqual(old[1], new[1])
            self.assertIs(old[0][1], new[0][1])
            torch.testing.assert_close(old[0][2], new[0][2], rtol=0, atol=0)

    def test_draft_backend_never_reads_dcp_group_or_remaps(self):
        cls = backend_class()
        namespace = cls._test_namespace
        namespace.update({
            "os": os,
            "parse_qsa_profile": lambda _: types.SimpleNamespace(variant="compressed", compress_ratio=4),
            "envs": types.SimpleNamespace(SGLANG_QSA_STALL_DIAGNOSTICS=types.SimpleNamespace(get=lambda: False)),
        })
        runner = types.SimpleNamespace(is_draft_worker=True)
        with patch.dict(os.environ, {"SGLANG_QSA_DCP": "1"}):
            backend = cls(runner)
        self.assertEqual(backend._qsa_dcp_size, 1)
        self.assertIsNone(backend._qsa_dcp_group)
        # The entire multi-step draft class is unchanged from the sealed runtime.
        sources = []
        for prefix in ("tests/fixtures/base", "patch/files"):
            tree = ast.parse((ROOT / prefix / "sglang/srt/layers/attention/qwen_sparse_attn_backend.py").read_text())
            node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QwenSparseMultiStepDraftBackend")
            sources.append(ast.dump(node, include_attributes=False))
        self.assertEqual(*sources)

    def test_two_process_gloo_actual_backend_merge(self):
        self.assertTrue(dist.is_gloo_available(), "CPU test needs the gloo backend")
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="gloo-", dir=scratch) as path:
            mp.spawn(gloo_worker, args=(str(Path(path, "init")), path), nprocs=2, join=True)
            for rank in (0, 1):
                self.assertLessEqual(float(Path(path, f"rank{rank}.txt").read_text()), 1e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
