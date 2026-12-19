"""Run shipped Triton function bodies with CPU tensor/pointer operations.

This checks addressing and the online softmax without a GPU compiler. It does
not prove CUDA compilation, shared-memory use, or collective graph capture.
"""

from __future__ import annotations

import ast
from pathlib import Path
import types
import unittest

import torch

from test_dcp import QSA, dcp


class Pointer:
    def __init__(self, data, offset=0):
        self.data = data.reshape(-1)
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.data, self.offset + offset)

    __radd__ = __add__


class TensorLanguage:
    """Only operations used in the shipped kernels, backed by CPU PyTorch."""
    int32 = torch.int32
    int64 = torch.int64
    float32 = torch.float32
    constexpr = object

    def __init__(self):
        self.pid = (0, 0)
        self.math = types.SimpleNamespace(exp2=torch.exp2)

    def program_id(self, axis):
        return torch.tensor(self.pid[axis], dtype=torch.int64)

    @staticmethod
    def arange(start, end):
        return torch.arange(start, end)

    @staticmethod
    def load(ptr, mask=None, other=0):
        offset = torch.as_tensor(ptr.offset).long()
        if mask is None:
            return ptr.data[offset]
        mask = torch.as_tensor(mask).expand(offset.shape)
        # Invalid pointers must never be dereferenced, even in the interpreter.
        safe = torch.where(mask, offset, 0)
        return torch.where(mask, ptr.data[safe], other)

    @staticmethod
    def store(ptr, value, mask=None):
        offset, value = torch.broadcast_tensors(torch.as_tensor(ptr.offset).long(), torch.as_tensor(value))
        if mask is None:
            ptr.data[offset] = value.to(ptr.data.dtype)
        else:
            mask = torch.as_tensor(mask).expand(offset.shape)
            ptr.data[offset[mask]] = value[mask].to(ptr.data.dtype)

    @staticmethod
    def full(shape, value, dtype):
        return torch.full(shape, value, dtype=dtype)

    @staticmethod
    def zeros(shape, dtype):
        return torch.zeros(shape, dtype=dtype)

    @staticmethod
    def maximum(a, b):
        return torch.maximum(torch.as_tensor(a), torch.as_tensor(b))

    @staticmethod
    def minimum(a, b):
        return torch.minimum(torch.as_tensor(a), torch.as_tensor(b))

    @staticmethod
    def cdiv(a, b):
        return (a + b - 1) // b

    @staticmethod
    def dot(a, b, accumulator=None):
        result = a.float() @ b.float()
        return result if accumulator is None else result + accumulator

    where = staticmethod(torch.where)
    sum = staticmethod(torch.sum)
    log2 = staticmethod(torch.log2)
    max = staticmethod(lambda value, dim: value.max(dim).values)


def load_kernel(name, tl, path=None):
    path = path or QSA / "dcp_kernels.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    for arg in node.args.args:
        arg.annotation = None
    class Bitcast(ast.NodeTransformer):
        def visit_Call(self, call):
            self.generic_visit(call)
            if (isinstance(call.func, ast.Attribute) and call.func.attr == "to"
                    and any(kw.arg == "bitcast" and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True for kw in call.keywords)):
                return ast.copy_location(ast.Call(
                    func=ast.Name(id="cpu_bitcast", ctx=ast.Load()),
                    args=[call.func.value, *call.args], keywords=[],
                ), call)
            return call
    node = Bitcast().visit(node)
    namespace = {
        "tl": tl,
        "cpu_bitcast": lambda value, dtype: value.contiguous().view(dtype),
        "_e4m3_bits_to_bf16": lambda raw: raw.to(torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"), namespace)
    return namespace[name]


class ShippedKernelTests(unittest.TestCase):
    def test_compressed_score_kernel_addresses_shards_and_packs_stable_keys(self):
        from test_indexer_candidates import indexer

        torch.manual_seed(529)
        tl = TensorLanguage()
        kernel = load_kernel("_dcp_indexer_scores", tl, QSA / "dcp_indexer_kernels.py")
        rows, columns, dim = 6, 512, 128
        q = torch.randn(rows, 8, dim).bfloat16()
        q[:, 4:] = 99  # padded query heads must never affect scores
        q[1] = 0       # all scores tie; IDs supply the complete order
        cache = torch.randn(80, 1, dim).bfloat16()
        cache[0] = float("nan")  # reserved pages must never become candidates
        pages = torch.tensor([[7, 2, 5], [3, 1, 8], [0, 0, 0]], dtype=torch.int32)
        mapping = torch.tensor([0, 0, 1, 1, 2, 0], dtype=torch.int32)
        lengths = torch.tensor([171, 64, 170, 3, 1, 192], dtype=torch.int32)
        positions = torch.tensor([98, 63, 169, 2, 0, 190], dtype=torch.int32)
        for rank in (0, 1):
            result = torch.empty(rows, columns, dtype=torch.int64)
            for row in range(rows):
                for block in range(columns // 32):
                    tl.pid = (row, block)
                    kernel(*map(Pointer, (q, cache, pages, mapping, positions, lengths, result)),
                           Q_ROW=q.stride(0), Q_HEAD=q.stride(1), Q_DIM=q.stride(2),
                           K_ROW=cache.stride(0), K_DIM=cache.stride(2),
                           PAGE_ROW=pages.stride(0), PAGES=pages.shape[1],
                           LOCAL_GROUPS=columns, PAGE_SIZE=8, RANK=rank,
                           HEADS=4, DIM=128, RATIO=4, BLOCK=32)
            for row in range(rows):
                visible = min(int(positions[row]) + 1, int(lengths[row])) // 4
                expected_scores, expected_ids = [], []
                for local in range(pages.shape[1] * 8):
                    group = local * 2 + rank
                    page = int(pages[mapping[row], local // 8])
                    if page > 0 and group < visible:
                        key = cache[page * 8 + local % 8, 0].float()
                        score = (q[row, :4].float() @ key).relu().sum() * (dim ** -0.5)
                        expected_scores.append(score)
                        expected_ids.append(group)
                selected = indexer.merge_candidates(result[row:row+1], 512)[0]
                if expected_ids:
                    # Dot/reduction tiles may round the final FP32 bit
                    # differently. Compare the actual selected global order.
                    wanted = indexer.merge_candidates(indexer.pack_candidates(
                        torch.stack(expected_scores)[None],
                        torch.tensor(expected_ids, dtype=torch.int64)), 512)[0]
                    torch.testing.assert_close(selected, wanted)
                else:
                    self.assertTrue((selected == -1).all())
            self.assertTrue((result[3:5] == -1).all())

    def test_existing_masked_store_writes_only_owned_rows(self):
        tl = TensorLanguage()
        from test_dcp import ROOT
        path = ROOT / "tests/fixtures/base/sglang/srt/mem_cache/memory_pool.py"
        kernel = load_kernel("masked_set_kv_buffer_kernel", tl, path)
        virtual = torch.tensor([0, 64, 65, 66, 67, 128, 129])
        keys = torch.arange(7 * 256).reshape(7, 1, 256).to(torch.uint8)
        values = 255 - keys
        for rank in (0, 1):
            locations, mask = dcp.remap_write_slots(virtual, rank)
            out_k = torch.zeros(96, 1, 256, dtype=torch.uint8)
            out_v = torch.zeros_like(out_k)
            for row in range(7):
                tl.pid = (row, 0)
                kernel(*map(Pointer, (keys, values, out_k, out_v, locations, mask)),
                       N=7, H=1, D=256, CHUNK=128,
                       k_stride_B=keys.stride(0), k_stride_H=keys.stride(1),
                       v_stride_B=values.stride(0), v_stride_H=values.stride(1))
            torch.testing.assert_close(out_k[locations[mask]], keys[mask])
            torch.testing.assert_close(out_v[locations[mask]], values[mask])
            self.assertTrue((out_k[0] == 0).all())

    def test_selection_kernel_matches_reference_on_random_pages(self):
        torch.manual_seed(529)
        tl = TensorLanguage()
        kernel = load_kernel("_dcp_selection", tl)
        for rank in (0, 1):
            # Permute aligned pages so logical and physical page IDs differ.
            mapping = torch.cat([torch.randperm(7)[:, None] * 64 + torch.arange(64)[None] + 64 for _ in range(3)], 1).int()
            lengths = torch.randint(1, mapping.shape[1] + 1, (7,)).int()
            requests = torch.randperm(7).int()
            row_to_batch = torch.tensor([0, 3, 5, 1, 1, 0, 6], dtype=torch.int32)
            indices = torch.randint(-12, mapping.shape[1] + 12, (7, 67)).int()
            indices[0].fill_(-1)
            slots = torch.full_like(indices, -999)
            counts = torch.full((7,), -1, dtype=torch.int32)
            for row in range(7):
                tl.pid = (row, 0)
                kernel(*map(Pointer, (indices, mapping, requests, lengths, row_to_batch, slots, counts)),
                       REQ_STRIDE=mapping.stride(0), REQ_WIDTH=mapping.shape[1],
                       IDX_STRIDE=indices.stride(0), SLOT_STRIDE=slots.stride(0),
                       TOPK=indices.shape[1], RANK=rank, BLOCK=128)
            wanted, wanted_counts, _ = dcp.local_selected_slots(
                indices, mapping, requests[row_to_batch.long()], lengths[row_to_batch.long()], rank,
            )
            torch.testing.assert_close(slots, wanted)
            torch.testing.assert_close(counts, wanted_counts)

    def test_attention_kernel_lse_and_empty_block_handling(self):
        torch.manual_seed(529)
        tl = TensorLanguage()
        kernel = load_kernel("_dcp_sparse_attention", tl)
        for fp8 in (False, True):
            rows, heads, dim, topk = 4, 12, 256, 51
            q = torch.randn(rows, heads, dim).bfloat16()
            k = torch.randn(128, 1, dim).bfloat16()
            v = torch.randn(128, 1, dim).bfloat16()
            if fp8:
                k, v = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
            slots = torch.randint(1, 128, (rows, topk)).int()
            slots[0] = -1
            slots[1, :32] = -1  # two empty blocks before the first local key
            slots[2, 1::2] = -1  # peer holes throughout the row
            slots[3, 35:] = -1  # trailing empty block
            output = torch.full((rows, heads, dim), torch.nan)
            lse = torch.full((rows, heads), torch.nan)
            raw_k, raw_v = (k.view(torch.uint8), v.view(torch.uint8)) if fp8 else (k, v)
            for row in range(rows):
                tl.pid = (row, 0)
                kernel(*map(Pointer, (q, raw_k, raw_v, slots, output, lse)),
                       SCALE=dim ** -0.5, TOPK=topk,
                       Q_ROW=q.stride(0), Q_HEAD=q.stride(1), Q_DIM=q.stride(2),
                       K_ROW=k.stride(0), K_HEAD=k.stride(1), K_DIM=k.stride(2),
                       V_ROW=v.stride(0), V_HEAD=v.stride(1), V_DIM=v.stride(2),
                       SLOT_ROW=slots.stride(0), NUM_KV_HEADS=1, GROUP_SIZE=heads,
                       HEAD_DIM=dim, BLOCK_M=16, BLOCK_N=16, FP8_E4M3=fp8)
            expected, expected_lse = dcp.sparse_attention_lse_reference(q, k, v, slots, dim ** -0.5)
            # The GPU dot casts softmax probabilities to BF16 before PV. This
            # known rounding step is absent in the full FP32 reference.
            torch.testing.assert_close(output, expected, rtol=0.01, atol=0.004)
            torch.testing.assert_close(lse, expected_lse, rtol=1e-5, atol=1e-5)
            self.assertTrue(torch.isfinite(output).all())
            self.assertTrue(torch.isneginf(lse[0]).all())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
