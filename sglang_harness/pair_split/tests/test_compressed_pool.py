"""CPU checks for pair-split compressed QSA pools and HiCache pages."""

from __future__ import annotations

import ast
from pathlib import Path
import random
import sys
import threading
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "patch/files/sglang/srt/mem_cache/qsa_kv_pool.py"
HOST = ROOT / "patch/files/sglang/srt/mem_cache/pool_host/qsa.py"


def _pool_methods():
    tree = ast.parse(POOL.read_text())
    pool_cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "QSATokenToKVPool"
    )
    wanted = {
        "remap_qsa_compressed_write_locs",
        "set_qsa_compressed_k_buffer",
    }
    methods = [
        node for node in pool_cls.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    ns = {"torch": torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), str(POOL), "exec"), ns)
    return ns


def _host_class(overrides=None):
    tree = ast.parse(HOST.read_text())
    node = next(
        item for item in tree.body
        if isinstance(item, ast.ClassDef) and item.name == "QSACompressedPoolHost"
    )

    class HostKVCache:
        def clear(self):
            for buffer in self.kv_buffer:
                buffer.zero_()

    def alloc(shape, *, dtype, device, pin_memory, allocator):
        return torch.zeros(shape, dtype=dtype, device="cpu")

    namespace = {
        "torch": torch,
        "Sequence": __import__("typing").Sequence,
        "HostKVCache": HostKVCache,
        "host_memory_budget_bytes": lambda: 10**12,
        "ALLOC_MEMORY_FUNCS": {"cpu": alloc},
        "get_allocator_from_storage": lambda kind: object(),
        "threading": threading,
        "logger": types.SimpleNamespace(info=lambda *args, **kwargs: None),
        "_is_cuda": False,
        "_is_hip": False,
    }
    if overrides:
        namespace.update(overrides)
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(HOST), "exec"), namespace)
    return namespace["QSACompressedPoolHost"]


class CompressedPairSplitTests(unittest.TestCase):
    def test_target_rank_resolution_uses_runtime_context_and_fails_closed(self):
        tree = ast.parse(POOL.read_text())
        resolver = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_resolve_qsa_dcp_rank"
        )
        namespace = {}
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(body=[resolver], type_ignores=[])
                ),
                str(POOL),
                "exec",
            ),
            namespace,
        )
        runtime_context = types.ModuleType("sglang.srt.runtime_context")
        for rank, expected in ((0, 0), (1, 1)):
            runtime_context.get_parallel = lambda rank=rank: types.SimpleNamespace(
                attn_dcp_rank=rank
            )
            with patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime_context}):
                self.assertEqual(namespace["_resolve_qsa_dcp_rank"](2), expected)
        runtime_context.get_parallel = lambda: types.SimpleNamespace(attn_dcp_rank=3)
        with patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime_context}):
            with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                namespace["_resolve_qsa_dcp_rank"](2)
        self.assertEqual(namespace["_resolve_qsa_dcp_rank"](1), 0)

    def test_owner_mapping_masks_peer_padding_and_preserves_rank_local_rows(self):
        methods = _pool_methods()
        for rank, expected in (
            (0, [-1, -1, 1, -1, -1, 2]),
            (1, [-1, 0, -1, 1, -1, -1]),
        ):
            pool = types.SimpleNamespace(qsa_dcp_size=2, qsa_dcp_rank=rank)
            pool.remap_qsa_compressed_write_locs = types.MethodType(
                methods["remap_qsa_compressed_write_locs"], pool
            )
            logical = torch.tensor([0, 1, 2, 3, -1, 4])
            actual = pool.remap_qsa_compressed_write_locs(logical)
            self.assertEqual(actual.tolist(), expected)

            buffer = torch.full((4, 1, 2), 99, dtype=torch.uint8)
            pool.get_qsa_compressed_k_buffer = lambda layer: buffer
            pool.set_qsa_compressed_k_buffer = types.MethodType(
                methods["set_qsa_compressed_k_buffer"], pool
            )
            values = torch.arange(12, dtype=torch.uint8).view(6, 1, 2)
            pool.set_qsa_compressed_k_buffer(0, logical, values)
            for source, destination in enumerate(expected):
                if destination >= 0:
                    torch.testing.assert_close(
                        buffer[destination], values[source]
                    )
            # Peer rows, negative rows, and sentinel group zero do not write.
            self.assertFalse(torch.any(buffer == values[0]))

    def test_physical_capacity_and_page_are_half_of_target_logical(self):
        tree = ast.parse(POOL.read_text())
        layout = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_qsa_compressed_layout"
        )
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[layout], type_ignores=[])), str(POOL), "exec"), namespace)
        logical_capacity, logical_page = namespace["_qsa_compressed_layout"](
            size=128, page_size=32, compress_ratio=4, dcp_size=2
        )
        physical_capacity = (logical_capacity + 1) // 2
        physical_page = logical_page // 2
        self.assertEqual((logical_capacity, logical_page), (80, 16))
        self.assertEqual((physical_capacity, physical_page), (40, 8))
        draft_capacity, draft_page = namespace["_qsa_compressed_layout"](
            size=256, page_size=64, compress_ratio=4, dcp_size=1
        )
        self.assertEqual((draft_capacity, draft_page), (80, 16))

    def test_target_split_and_draft_replicated_host_pages_roundtrip(self):
        Host = _host_class()
        target_buffers = [
            torch.arange(32 * 2, dtype=torch.uint8).view(32, 1, 2),
            (torch.arange(32 * 2, dtype=torch.uint8) + 41).view(32, 1, 2),
        ]
        draft_buffers = [
            (torch.arange(64 * 2, dtype=torch.uint8) + 73).view(64, 1, 2)
        ]
        target = types.SimpleNamespace(
            device="cpu",
            index_state_dtype=torch.uint8,
            qsa_compressed_k_buffer_pool=target_buffers,
            qsa_compress_ratio=4,
            qsa_index_kv_heads=1,
            qsa_index_head_dim=2,
            qsa_dcp_size=2,
            qsa_dcp_rank=0,
            qsa_compressed_page_size=8,
            qsa_compressed_logical_page_size=16,
        )
        draft = types.SimpleNamespace(
            device="cpu",
            index_state_dtype=torch.uint8,
            qsa_compressed_k_buffer_pool=draft_buffers,
            qsa_compress_ratio=4,
            qsa_index_kv_heads=1,
            qsa_index_head_dim=2,
            qsa_dcp_size=1,
            qsa_compressed_page_size=16,
            qsa_compressed_logical_page_size=16,
        )
        anchor = types.SimpleNamespace(
            logical_page_size=64,
            logical_size=256,
            page_num=4,
        )
        host = Host(
            target,
            anchor,
            "page_first_direct",
            draft_device_pools=(draft,),
            pin_memory=False,
            device="cpu",
            allocator_type="default",
        )

        rng = random.Random(529)
        host_pages = rng.sample(range(4), 2)
        device_pages = rng.sample(range(4), 2)
        while set(host_pages) == set(device_pages):
            device_pages = rng.sample(range(4), 2)
        host_indices = torch.cat(
            [torch.arange(page * 64, (page + 1) * 64) for page in host_pages]
        )
        device_indices = torch.cat(
            [torch.arange(page * 64, (page + 1) * 64) for page in device_pages]
        )
        target_original = [buffer.clone() for buffer in target_buffers]
        draft_original = [buffer.clone() for buffer in draft_buffers]

        host.backup_from_device_all_layer(
            target, host_indices, device_indices, "direct"
        )
        host.backup_from_device_all_layer(
            draft, host_indices, device_indices, "direct"
        )
        serialized = host.get_data_page(host_pages[0] * 64)
        self.assertEqual(serialized.numel(), host.split_page_elements)
        target_view = host._split_host_target_view()
        draft_view = host._split_host_draft_view()
        for hpage, dpage in zip(host_pages, device_pages):
            for layer in range(2):
                torch.testing.assert_close(
                    target_view[hpage, layer],
                    target_original[layer][dpage * 8 : (dpage + 1) * 8],
                )
            torch.testing.assert_close(
                draft_view[hpage, 0],
                draft_original[0][dpage * 16 : (dpage + 1) * 16],
            )

        for buffer in target_buffers + draft_buffers:
            buffer.zero_()
        for layer in range(2):
            host.load_to_device_per_layer(
                target,
                host_indices,
                device_indices,
                layer,
                "direct",
            )
        host.load_to_device_per_layer(
            draft,
            host_indices,
            device_indices,
            2,
            "direct",
            is_draft=True,
        )
        for actual, expected in zip(target_buffers, target_original):
            for page in device_pages:
                torch.testing.assert_close(
                    actual[page * 8 : (page + 1) * 8],
                    expected[page * 8 : (page + 1) * 8],
                )
            for page in set(range(4)) - set(device_pages):
                self.assertFalse(torch.any(actual[page * 8 : (page + 1) * 8]))
        for actual, expected in zip(draft_buffers, draft_original):
            for page in device_pages:
                torch.testing.assert_close(
                    actual[page * 16 : (page + 1) * 16],
                    expected[page * 16 : (page + 1) * 16],
                )
            for page in set(range(4)) - set(device_pages):
                self.assertFalse(torch.any(actual[page * 16 : (page + 1) * 16]))

        # Page serialization restores both segment geometries in one entry.
        clone = Host(
            target,
            anchor,
            "page_first_direct",
            draft_device_pools=(draft,),
            pin_memory=False,
            device="cpu",
            allocator_type="default",
        )
        clone.set_from_flat_data_page(host_pages[0] * 64, serialized)
        torch.testing.assert_close(
            clone.get_data_page(host_pages[0] * 64), serialized
        )

    def test_gpu_transfer_branches_keep_target_and_draft_page_offsets(self):
        """Exercise actual direct/kernel calls with CPU transfer emulators."""

        for backend in ("direct", "kernel"):
            calls = []

            def page_indices(indices, rows):
                return [(int(value) // rows, int(value) % rows) for value in indices]

            def direct_backup(**kwargs):
                calls.append(("direct_backup", kwargs.copy()))
                sources = kwargs["src_ptrs"]
                host = kwargs["dst_ptrs"][0]
                source_rows = page_indices(kwargs["src_indices"].tolist(), kwargs["page_size"])
                dest_rows = page_indices(kwargs["dst_indices"].tolist(), kwargs["page_size"])
                for layer, source in enumerate(sources):
                    source = source.reshape(-1, kwargs["page_size"], 2)
                    for (sp, sr), (dp, dr) in zip(source_rows, dest_rows):
                        host[dp, layer, dr].copy_(source[sp, sr].view_as(host[dp, layer, dr]))

            def direct_load(**kwargs):
                calls.append(("direct_load", kwargs.copy()))
                host = kwargs["src_ptrs"][0]
                destination = kwargs["dst_ptrs"][0].reshape(-1, kwargs["page_size"], 2)
                source_rows = page_indices(kwargs["src_indices"].tolist(), kwargs["page_size"])
                dest_rows = page_indices(kwargs["dst_indices"].tolist(), kwargs["page_size"])
                layer = kwargs["layer_id"]
                for (sp, sr), (dp, dr) in zip(source_rows, dest_rows):
                    destination[dp, dr].copy_(host[sp, layer, sr].reshape_as(destination[dp, dr]))

            def kernel_backup(**kwargs):
                calls.append(("kernel_backup", kwargs.copy()))
                host = kwargs["dst"].reshape(-1)
                rows = kwargs["item_size"] // (1 * 2)  # uint8 row bytes, two elements per row
                row_elems = rows * 2
                item_elems = kwargs["item_size"]
                full_page = kwargs["dst_layout_dim"]
                for layer, pointer in enumerate(kwargs["src_layers"].tolist()):
                    source = device_by_ptr[pointer].reshape(-1, item_elems)
                    for sp, dp in zip(kwargs["src_indices"].tolist(), kwargs["dst_indices"].tolist()):
                        dst_offset = dp * full_page + layer * item_elems
                        host[dst_offset : dst_offset + item_elems].copy_(source[sp])

            def kernel_load(**kwargs):
                calls.append(("kernel_load", kwargs.copy()))
                source = kwargs["src"].reshape(-1)
                rows = kwargs["item_size"] // 2
                destination = kwargs["dst"].reshape(-1, rows, 2)
                item_elems = kwargs["item_size"]
                full_page = kwargs["src_layout_dim"]
                layer = kwargs["layer_id"]
                for sp, dp in zip(kwargs["src_indices"].tolist(), kwargs["dst_indices"].tolist()):
                    src_offset = sp * full_page + layer * item_elems
                    destination[dp, :rows].copy_(source[src_offset : src_offset + item_elems].reshape(rows, 2))

            def as_cpu_tensor(data, *, dtype=None, device=None):
                return torch.tensor(data, dtype=dtype, device="cpu")

            torch_stub = types.SimpleNamespace(**{
                key: getattr(torch, key) for key in dir(torch) if not key.startswith("_")
            })
            torch_stub.tensor = as_cpu_tensor
            Host = _host_class({
                "transfer_kv_all_layer_direct_lf_pf": direct_backup,
                "transfer_kv_per_layer_direct_pf_lf": direct_load,
                "transfer_kv_all_layer_mla_lf_pf": kernel_backup,
                "transfer_kv_per_layer_mla_pf_lf": kernel_load,
                "torch": torch_stub,
                "ALLOC_MEMORY_FUNCS": {
                    "cpu": lambda shape, *, dtype, device, pin_memory, allocator:
                    torch.zeros(shape, dtype=dtype, device="cpu"),
                    "cuda": lambda shape, *, dtype, device, pin_memory, allocator:
                    torch.zeros(shape, dtype=dtype, device="cpu"),
                },
            })
            # Keep the class on CPU while it prepares metadata as if its device
            # were CUDA. CUDA pointer arrays are metadata only in this test.

            target_buffers = [
                torch.arange(64, dtype=torch.uint8).view(32, 1, 2),
                (torch.arange(64, dtype=torch.uint8) + 37).view(32, 1, 2),
            ]
            draft_buffers = [
                (torch.arange(128, dtype=torch.uint8) + 71).view(64, 1, 2)
            ]
            target = types.SimpleNamespace(
                device="cuda", index_state_dtype=torch.uint8,
                qsa_compressed_k_buffer_pool=target_buffers, qsa_compress_ratio=4,
                qsa_index_kv_heads=1, qsa_index_head_dim=2, qsa_dcp_size=2,
                qsa_dcp_rank=0, qsa_compressed_page_size=8,
                qsa_compressed_logical_page_size=16,
            )
            draft = types.SimpleNamespace(
                device="cuda", index_state_dtype=torch.uint8,
                qsa_compressed_k_buffer_pool=draft_buffers, qsa_compress_ratio=4,
                qsa_index_kv_heads=1, qsa_index_head_dim=2, qsa_dcp_size=1,
                qsa_compressed_page_size=16, qsa_compressed_logical_page_size=16,
            )
            anchor = types.SimpleNamespace(logical_page_size=64, logical_size=256, page_num=4)
            host = Host(target, anchor, "layer_first", draft_device_pools=(draft,),
                        pin_memory=False, device="cpu", allocator_type="default")

            device_by_ptr = {
                buffer.data_ptr(): buffer
                for buffer in target_buffers + draft_buffers
            }
            original = [[buffer.clone() for buffer in target_buffers], [buffer.clone() for buffer in draft_buffers]]
            host_pages, device_pages = [3, 1], [2, 0]
            host_indices = torch.cat([torch.arange(page * 64, (page + 1) * 64) for page in host_pages])
            device_indices = torch.cat([torch.arange(page * 64, (page + 1) * 64) for page in device_pages])

            for pool in (target, draft):
                if backend == "direct":
                    host._split_backup_from_device(pool, host_indices, device_indices, backend)
                else:
                    host._split_backup_from_device(pool, host_indices, device_indices, backend)

            for buffers in (target_buffers, draft_buffers):
                for buffer in buffers:
                    buffer.zero_()
            for layer in range(2):
                host._split_load_to_device(target, host_indices, device_indices, layer, backend, is_draft=False)
            host._split_load_to_device(draft, host_indices, device_indices, 2, backend, is_draft=True)

            for actual, expected in zip(target_buffers, original[0]):
                for page in device_pages:
                    torch.testing.assert_close(actual[page * 8 : (page + 1) * 8], expected[page * 8 : (page + 1) * 8])
            for actual, expected in zip(draft_buffers, original[1]):
                for page in device_pages:
                    torch.testing.assert_close(actual[page * 16 : (page + 1) * 16], expected[page * 16 : (page + 1) * 16])

            if backend == "direct":
                backup_page_sizes = [
                    kwargs["page_size"] for kind, kwargs in calls
                    if kind == "direct_backup"
                ]
                load_page_sizes = [
                    kwargs["page_size"] for kind, kwargs in calls
                    if kind == "direct_load"
                ]
                self.assertEqual(backup_page_sizes, [8, 16])
                self.assertEqual(load_page_sizes, [8, 8, 16])
                self.assertEqual(
                    [kwargs["src_indices"].tolist() for kind, kwargs in calls if kind == "direct_backup"][0],
                    [16, 17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7],
                )
            else:
                backups = [kwargs for kind, kwargs in calls if kind == "kernel_backup"]
                loads = [kwargs for kind, kwargs in calls if kind == "kernel_load"]
                self.assertEqual([kwargs["item_size"] for kwargs in backups], [16, 32])
                self.assertEqual([kwargs["item_size"] for kwargs in loads], [16, 16, 32])
                self.assertTrue(all(kwargs["dst_layout_dim"] == host.page_layout_bytes for kwargs in backups))
                self.assertTrue(all(kwargs["src_layout_dim"] == host.page_layout_bytes for kwargs in loads))

    def test_split_page_serialization_is_page_first_for_layer_first_option(self):
        Host = _host_class()
        target = types.SimpleNamespace(
            device="cpu", index_state_dtype=torch.uint8,
            qsa_compressed_k_buffer_pool=[torch.zeros((32, 1, 2), dtype=torch.uint8)],
            qsa_compress_ratio=4, qsa_index_kv_heads=1, qsa_index_head_dim=2,
            qsa_dcp_size=2, qsa_dcp_rank=0, qsa_compressed_page_size=8,
            qsa_compressed_logical_page_size=16,
        )
        anchor = types.SimpleNamespace(logical_page_size=64, logical_size=128, page_num=2)
        host = Host(target, anchor, "layer_first", pin_memory=False, device="cpu", allocator_type="default")
        host.compressed_k_buffer[1].fill_(23)
        self.assertTrue(torch.all(host.get_data_page(64) == 23))
        host.set_from_flat_data_page(0, torch.full((host.split_page_elements,), 41, dtype=torch.uint8))
        self.assertTrue(torch.all(host.get_data_page(0) == 41))


if __name__ == "__main__":
    unittest.main()
