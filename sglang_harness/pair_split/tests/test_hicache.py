"""CPU checks for the pair_split HiCache DCP slot mapping."""

import ast
import os
import pathlib
import types
import unittest
from typing import Any, Callable, Optional

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = ROOT / "tests/fixtures/base/sglang/srt/mem_cache/pool_host/base.py"
MHA = ROOT / "patch/files/sglang/srt/mem_cache/pool_host/mha.py"
QSA = ROOT / "patch/files/sglang/srt/mem_cache/pool_host/qsa.py"
ASSEMBLER = ROOT / "patch/files/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py"
QSA_DEVICE = ROOT / "tests/fixtures/base/sglang/srt/mem_cache/qsa_kv_pool.py"


def _host_mapping_methods():
    tree = ast.parse(BASE.read_text())
    host_class = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "HostKVCache"
    )
    names = {"logical_size", "logical_page_size", "maybe_dcp_kernel_indices"}
    methods = [node for node in host_class.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
    module = ast.Module(body=methods, type_ignores=[])
    namespace = {"torch": torch}
    exec(compile(ast.fix_missing_locations(module), str(BASE), "exec"), namespace)
    return namespace


def _actual_mha_transfer_methods():
    tree = ast.parse(MHA.read_text())
    host_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MHATokenToKVPoolHost"
    )
    wanted = {
        "load_to_device_per_layer",
        "backup_from_device_all_layer",
        "_resolve_device_transfer_buffers",
    }
    methods = [
        node for node in host_class.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    namespace = {"torch": torch}

    def transfer_one_layer(**kwargs):
        src_indices = kwargs["src_indices"].long()
        dst_indices = kwargs["dst_indices"].long()
        kwargs["dst_k"][dst_indices] = kwargs["src_k"][src_indices]
        kwargs["dst_v"][dst_indices] = kwargs["src_v"][src_indices]

    def transfer_all_layers(**kwargs):
        src_indices = kwargs["src_indices"].long()
        dst_indices = kwargs["dst_indices"].long()
        for layer in range(kwargs["num_layers"]):
            kwargs["dst_k_layers"][layer][dst_indices] = (
                kwargs["src_k_layers"][layer][src_indices]
            )
            kwargs["dst_v_layers"][layer][dst_indices] = (
                kwargs["src_v_layers"][layer][src_indices]
            )

    namespace["transfer_kv_per_layer"] = transfer_one_layer
    namespace["transfer_kv_all_layer"] = transfer_all_layers
    module = ast.Module(body=methods, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(MHA), "exec"), namespace)
    return namespace


class HiCacheDCPTests(unittest.TestCase):
    def setUp(self):
        self.methods = _host_mapping_methods()

    def test_virtual_pages_translate_to_each_rank_physical_rows(self):
        # Two widened virtual pages (64 slots each) map to two 32-row physical
        # pages on both ranks. This checks slot parity, page boundaries, and
        # unique per-rank row indices.
        for rank in (0, 1):
            pool = types.SimpleNamespace(dcp_size=2, dcp_rank=rank, size=64, page_size=32)
            pool.maybe_dcp_kernel_indices = types.MethodType(
                self.methods["maybe_dcp_kernel_indices"], pool
            )
            logical = torch.arange(128, dtype=torch.int64)
            physical = pool.maybe_dcp_kernel_indices(logical)
            expected = torch.arange(64, dtype=torch.int64)
            self.assertTrue(torch.equal(physical, expected))
            self.assertEqual(self.methods["logical_size"].fget(pool), 128)
            self.assertEqual(self.methods["logical_page_size"].fget(pool), 64)
            self.assertEqual(torch.unique(physical).numel(), physical.numel())

    def test_incomplete_virtual_page_run_is_rejected(self):
        pool = types.SimpleNamespace(dcp_size=2, dcp_rank=1)
        pool.maybe_dcp_kernel_indices = types.MethodType(
            self.methods["maybe_dcp_kernel_indices"], pool
        )
        with self.assertRaises(AssertionError):
            pool.maybe_dcp_kernel_indices(torch.arange(3, dtype=torch.int64))

    def test_main_mha_load_and_backup_translate_both_index_spaces(self):
        tree = ast.parse(MHA.read_text())
        host_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MHATokenToKVPoolHost")
        methods = {n.name: n for n in host_class.body if isinstance(n, ast.FunctionDef)}
        for name in ("load_to_device_per_layer", "backup_from_device_all_layer"):
            calls = [
                n for n in ast.walk(methods[name])
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "maybe_dcp_kernel_indices"
            ]
            self.assertEqual(len(calls), 2, name)

    def test_actual_mha_loader_remaps_target_but_keeps_draft_slots(self):
        tree = ast.parse(MHA.read_text())
        host_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MHATokenToKVPoolHost")
        method = next(n for n in host_class.body if isinstance(n, ast.FunctionDef) and n.name == "load_to_device_per_layer")
        transfers = []
        namespace = {
            "transfer_kv_per_layer_pf_lf": lambda **kwargs: transfers.append(kwargs),
        }
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(MHA), "exec"), namespace)
        mapping = _host_mapping_methods()["maybe_dcp_kernel_indices"]
        host = types.SimpleNamespace(
            maybe_dcp_kernel_indices=lambda indices: mapping(
                types.SimpleNamespace(dcp_size=2, dcp_rank=1), indices
            ),
            device_pool=object(), layout="page_first", can_use_jit=False,
            _is_device_layer_owned=lambda pool, layer: True,
            _host_layer_index=lambda layer: layer,
            k_buffer=object(), v_buffer=object(), token_stride_size=8,
            layout_dim=16,
        )
        device = types.SimpleNamespace(k_buffer=["draft", "one", "two", "target"], v_buffer=["v0", "v1", "v2", "v3"])
        slots = torch.arange(64, 128, dtype=torch.int64)
        namespace["load_to_device_per_layer"](
            host, device, slots, slots, 3, "kernel", is_draft=False
        )
        torch.testing.assert_close(transfers[-1]["src_indices"], torch.arange(32, 64))
        torch.testing.assert_close(transfers[-1]["dst_indices"], torch.arange(32, 64))
        self.assertEqual(transfers[-1]["layer_id"], 3)
        self.assertIs(transfers[-1]["dst_k"], device.k_buffer[3])
        namespace["load_to_device_per_layer"](
            host, device, slots, slots, 0, "kernel", is_draft=True
        )
        torch.testing.assert_close(transfers[-1]["src_indices"], slots)
        torch.testing.assert_close(transfers[-1]["dst_indices"], slots)
        self.assertEqual(transfers[-1]["layer_id"], 0)
        self.assertIs(transfers[-1]["dst_k"], device.k_buffer[0])

    def test_separate_draft_host_backup_and_load_roundtrip_virtual_slots(self):
        """Execute the patched MHA transfer methods on a replicated draft pool."""
        transfer_methods = _actual_mha_transfer_methods()
        mapping = self.methods["maybe_dcp_kernel_indices"]
        float8 = getattr(torch, "float8_e4m3fn", torch.uint8)

        for parent_rank in (0, 1):
            with self.subTest(parent_dcp_rank=parent_rank):
                # Main target KV has only 64 physical rows. Draft uses the
                # 64-wide virtual page space and accesses later pages.
                device_slots = torch.arange(128, 192, dtype=torch.int64)
                host_slots = torch.arange(192, 256, dtype=torch.int64)
                self.assertGreater(int(device_slots.min()), 64)
                self.assertGreater(int(host_slots.min()), 64)
                self.assertNotEqual(int(device_slots[0] // 64), int(host_slots[0] // 64))

                device_values = (
                    torch.arange(256, dtype=torch.float32).div(32).to(float8)
                )
                device_k = device_values.view(1, 256, 1).clone()
                device_v = (
                    torch.arange(256, dtype=torch.float32)
                    .div(32)
                    .add(0.25)
                    .to(float8)
                    .view(1, 256, 1)
                    .clone()
                )
                device_pool = types.SimpleNamespace(
                    layer_num=1,
                    layer_shard_enabled=False,
                    k_buffer=[device_k[0]],
                    v_buffer=[device_v[0]],
                    k_data_ptrs=[device_k[0]],
                    v_data_ptrs=[device_v[0]],
                )
                host_k = torch.zeros((1, 320, 1), dtype=float8)
                host_v = torch.zeros_like(host_k)
                host = types.SimpleNamespace(
                    device_pool=device_pool,
                    dcp_size=1,
                    dcp_rank=0,
                    page_size=64,
                    size=320,
                    layer_num=1,
                    target_layer_num=1,
                    mtp_draft_device_pools=(),
                    layout="layer_first",
                    can_use_jit=False,
                    can_use_write_back_jit=False,
                    element_dim=1,
                    token_stride_size=1,
                    k_buffer=host_k,
                    v_buffer=host_v,
                    k_data_ptrs=[host_k[0]],
                    v_data_ptrs=[host_v[0]],
                )
                host.maybe_dcp_kernel_indices = types.MethodType(
                    mapping, host
                )
                host._is_device_layer_owned = lambda pool, layer: True
                host._host_layer_index = lambda layer: layer
                for method_name in (
                    "_resolve_device_transfer_buffers",
                    "load_to_device_per_layer",
                    "backup_from_device_all_layer",
                ):
                    setattr(
                        host,
                        method_name,
                        types.MethodType(transfer_methods[method_name], host),
                    )

                # DCP rank belongs to the parent target process. The standalone
                # draft host stays dcp_size=1 and does not filter its slots.
                host_indices = host_slots.clone()
                device_indices = device_slots.clone()
                original_k = device_k[0, device_indices].clone()
                original_v = device_v[0, device_indices].clone()
                host.backup_from_device_all_layer(
                    device_pool, host_indices, device_indices, "kernel"
                )
                torch.testing.assert_close(host_k[0, host_indices], original_k)
                torch.testing.assert_close(host_v[0, host_indices], original_v)

                device_k[0, device_indices] = 0
                device_v[0, device_indices] = 0
                host.load_to_device_per_layer(
                    device_pool,
                    host_indices,
                    device_indices,
                    0,
                    "kernel",
                )
                torch.testing.assert_close(device_k[0, device_indices], original_k)
                torch.testing.assert_close(device_v[0, device_indices], original_v)

    def test_separate_draft_direct_page_first_roundtrip_virtual_slots(self):
        """Exercise the actual direct backend with page-first host storage."""
        tree = ast.parse(MHA.read_text())
        host_class = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "MHATokenToKVPoolHost"
        )
        wanted = {
            "load_to_device_per_layer",
            "backup_from_device_all_layer",
            "_resolve_device_transfer_buffers",
        }
        methods = [
            node for node in host_class.body
            if isinstance(node, ast.FunctionDef) and node.name in wanted
        ]
        mapping = self.methods["maybe_dcp_kernel_indices"]

        def host_slot_view(buffer):
            # Convert [page, layer, slot, head, dim] to virtual-slot order.
            return buffer.permute(0, 2, 1, 3, 4).reshape(
                buffer.shape[0] * buffer.shape[2], buffer.shape[1], *buffer.shape[3:]
            )

        def backup_direct(**kwargs):
            self.assertEqual(kwargs["page_size"], 64)
            src_indices = kwargs["src_indices"].long()
            dst_indices = kwargs["dst_indices"].long()
            host_k = host_slot_view(kwargs["dst_ptrs"][0])
            host_v = host_slot_view(kwargs["dst_ptrs"][1])
            host_k[dst_indices, 0] = kwargs["src_ptrs"][0][src_indices]
            host_v[dst_indices, 0] = kwargs["src_ptrs"][1][src_indices]

        def load_direct(**kwargs):
            self.assertEqual(kwargs["page_size"], 64)
            self.assertEqual(kwargs["layer_id"], 0)
            src_indices = kwargs["src_indices"].long()
            dst_indices = kwargs["dst_indices"].long()
            host_k = host_slot_view(kwargs["src_ptrs"][0])
            host_v = host_slot_view(kwargs["src_ptrs"][1])
            kwargs["dst_ptrs"][0][dst_indices] = host_k[src_indices, kwargs["layer_id"]]
            kwargs["dst_ptrs"][1][dst_indices] = host_v[src_indices, kwargs["layer_id"]]

        namespace = {
            "torch": torch,
            "transfer_kv_all_layer_direct_lf_pf": backup_direct,
            "transfer_kv_per_layer_direct_pf_lf": load_direct,
        }
        exec(
            compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), str(MHA), "exec"),
            namespace,
        )

        for parent_rank in (0, 1):
            with self.subTest(parent_dcp_rank=parent_rank):
                # These slots are outside the 64-row main target physical pool.
                device_indices = torch.arange(128, 192, dtype=torch.int64)
                host_indices = torch.arange(192, 256, dtype=torch.int64)
                self.assertGreater(int(device_indices.min()), 64)
                self.assertGreater(int(host_indices.min()), 64)
                self.assertNotEqual(
                    int(device_indices[0] // 64), int(host_indices[0] // 64)
                )

                device_k = torch.arange(512, dtype=torch.int64).remainder(251).to(torch.uint8).view(1, 256, 1, 2)
                device_v = (torch.arange(512, dtype=torch.int64).remainder(239) + 1).to(torch.uint8).view(1, 256, 1, 2)
                host_k = torch.zeros((2, 5, 1, 64, 1, 2), dtype=torch.uint8)
                host_v = torch.zeros_like(host_k)
                device_pool = types.SimpleNamespace(
                    layer_num=1,
                    layer_shard_enabled=False,
                    k_buffer=[device_k[0]],
                    v_buffer=[device_v[0]],
                    k_data_ptrs=[device_k[0]],
                    v_data_ptrs=[device_v[0]],
                )
                host = types.SimpleNamespace(
                    device_pool=device_pool,
                    dcp_size=1,
                    dcp_rank=0,
                    page_size=64,
                    size=320,
                    layer_num=1,
                    target_layer_num=1,
                    mtp_draft_device_pools=(),
                    layout="page_first_direct",
                    can_use_jit=False,
                    can_use_write_back_jit=False,
                    element_dim=2,
                    token_stride_size=2,
                    k_buffer=host_k[0],
                    v_buffer=host_v[0],
                    k_data_ptrs=[host_k[0]],
                    v_data_ptrs=[host_v[0]],
                )
                host.maybe_dcp_kernel_indices = types.MethodType(mapping, host)
                host._is_device_layer_owned = lambda pool, layer: True
                host._host_layer_index = lambda layer: layer
                for name in wanted:
                    setattr(host, name, types.MethodType(namespace[name], host))

                original_k = device_k[0, device_indices].clone()
                original_v = device_v[0, device_indices].clone()
                host.backup_from_device_all_layer(
                    device_pool, host_indices, device_indices, "direct"
                )
                host_flat_k = host_slot_view(host_k[0])
                host_flat_v = host_slot_view(host_v[0])
                torch.testing.assert_close(host_flat_k[host_indices, 0], original_k)
                torch.testing.assert_close(host_flat_v[host_indices, 0], original_v)

                device_k[0, device_indices] = 0
                device_v[0, device_indices] = 0
                host.load_to_device_per_layer(
                    device_pool,
                    host_indices,
                    device_indices,
                    0,
                    "direct",
                    is_draft=True,
                )
                torch.testing.assert_close(device_k[0, device_indices], original_k)
                torch.testing.assert_close(device_v[0, device_indices], original_v)

    def test_separate_draft_builder_requests_replicated_virtual_geometry(self):
        tree = ast.parse(ASSEMBLER.read_text())
        helper = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_build_mha_mla_host_pool"
        )
        helper_source = ast.unparse(helper)
        self.assertIn("page_size=page_size", helper_source)
        self.assertIn("if replicated_virtual", helper_source)
        self.assertIn("kwargs.update(dcp_size=1, dcp_rank=0)", helper_source)

        mha_tree = ast.parse(MHA.read_text())
        host_class = next(
            node for node in mha_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "MHATokenToKVPoolHost"
        )
        initializer = next(
            node for node in host_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        dcp_index = [arg.arg for arg in initializer.args.kwonlyargs].index("dcp_size")
        self.assertEqual(ast.literal_eval(initializer.args.kw_defaults[dcp_index]), 1)

    def test_actual_draft_builder_forces_replication_under_parent_dcp(self):
        """Execute the real helper and verify draft host geometry ignores parent DCP."""
        tree = ast.parse(ASSEMBLER.read_text())
        helper = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_build_mha_mla_host_pool"
        )
        # The helper's import is runtime-only. Remove it and provide a typed
        # pool stub so this test runs without importing the SGLang package.
        helper.body = [
            node for node in helper.body
            if not isinstance(node, ast.ImportFrom)
        ]
        constructed = []

        class MHATokenToKVPool:
            pass

        pool = MHATokenToKVPool()

        def host_cls(_pool):
            def construct(actual_pool, **kwargs):
                constructed.append((actual_pool, kwargs))
                return types.SimpleNamespace(**kwargs)
            return construct

        namespace = {
            "Any": Any,
            "Optional": Optional,
            "MHATokenToKVPool": MHATokenToKVPool,
            "get_mha_host_pool_cls": host_cls,
            "MLATokenToKVPoolHost": lambda *args, **kwargs: None,
        }
        exec(
            compile(ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[])), str(ASSEMBLER), "exec"),
            namespace,
        )

        # Both parent ranks use the same independent draft host layout.
        for parent_rank in (0, 1):
            with self.subTest(parent_dcp_rank=parent_rank):
                namespace["_build_mha_mla_host_pool"](
                    pool=pool,
                    host_to_device_ratio=2.0,
                    page_size=64,
                    layout="page_first",
                    allocator_type="pinned",
                    pool_label="draft",
                    host_size=1.0,
                    replicated_virtual=True,
                )
                actual_pool, kwargs = constructed[-1]
                self.assertIs(actual_pool, pool)
                self.assertEqual(kwargs["page_size"], 64)
                self.assertEqual(kwargs["dcp_size"], 1)
                self.assertEqual(kwargs["dcp_rank"], 0)

        # The target path keeps its existing behavior when the opt-in argument
        # is false: it does not override the process DCP geometry.
        namespace["_build_mha_mla_host_pool"](
            pool=pool,
            host_to_device_ratio=2.0,
            page_size=64,
            layout="page_first",
            allocator_type="pinned",
            pool_label="target",
            host_size=1.0,
        )
        self.assertNotIn("dcp_size", constructed[-1][1])
        self.assertNotIn("dcp_rank", constructed[-1][1])

    def test_qsa_compressed_host_pool_uses_virtual_geometry(self):
        source = QSA.read_text()
        self.assertIn("self.page_size = anchor_host.logical_page_size", source)
        self.assertIn("self.size = anchor_host.logical_size", source)

    def test_target_and_draft_host_roundtrip_use_distinct_slot_spaces(self):
        methods = _host_mapping_methods()
        logical_slots = torch.arange(128, dtype=torch.int64)
        for rank in (0, 1):
            target_pool = types.SimpleNamespace(dcp_size=2, dcp_rank=rank)
            translate = types.MethodType(
                methods["maybe_dcp_kernel_indices"], target_pool
            )
            target_physical = translate(logical_slots)
            target_device = torch.arange(64, dtype=torch.float32) + 1000
            target_host = torch.zeros_like(target_device)
            target_host[target_physical] = target_device[target_physical]
            target_restored = torch.zeros_like(target_device)
            target_restored[target_physical] = target_host[target_physical]
            self.assertTrue(torch.equal(target_restored, target_device))

            # The separate DRAFT entry uses dcp_size=1 and all logical slots.
            draft_device = torch.arange(128, dtype=torch.float32) + 2000
            draft_host = torch.zeros_like(draft_device)
            draft_host[logical_slots] = draft_device[logical_slots]
            draft_restored = torch.zeros_like(draft_device)
            draft_restored[logical_slots] = draft_host[logical_slots]
            self.assertTrue(torch.equal(draft_restored, draft_device))

        source = ASSEMBLER.read_text()
        self.assertIn("name=PoolName.DRAFT", source)
        self.assertIn("pool_name=PoolName.DRAFT", source)
        self.assertIn("host_to_device_ratio=kv_host_pool.logical_size / draft_pool.size", source)
        # The guarded branch removes packed drafts from the DCP target entry.
        self.assertIn("() if split_qsa_mtp_host_pools else mtp_draft_device_pools", source)

    def test_qsa_pending_ring_is_request_sized_not_dcp_page_sized(self):
        source = QSA_DEVICE.read_text()
        self.assertIn(
            "ring_slots = self.qsa_num_request_slots * self.qsa_ring_size",
            source,
        )
        # The raw key ring is per-request state. HiCache mirrors only the
        # compressed pages, whose geometry follows the virtual full-KV page.
        self.assertIn("self.compressed_page_size = self.page_size // self.compress_ratio", QSA.read_text())
        self.assertIn("self.page_size = anchor_host.logical_page_size", QSA.read_text())

    def test_mha_host_dcp_is_guarded_by_exact_switch_and_size(self):
        source = ASSEMBLER.read_text()
        self.assertIn('os.environ.get("SGLANG_QSA_DCP") == "1"', source)
        self.assertIn("parallel.attn_dcp_size == 2", source)

    def test_builder_executes_target_draft_qsa_mappings_and_capacities(self):
        """Run the real assembler function with CPU-only pool stubs."""
        tree = ast.parse(ASSEMBLER.read_text())
        node = next(
            item for item in tree.body
            if isinstance(item, ast.FunctionDef)
            and item.name == "build_hybrid_mamba_stack"
        )
        mapping_helper = next(
            item for item in tree.body
            if isinstance(item, ast.FunctionDef)
            and item.name == "_with_mtp_layer_mapping"
        )
        calls = {"entries": [], "kv_kwargs": {}, "controller": {}}

        class PoolName:
            KV = "kv"
            MAMBA = "mamba"
            DRAFT = "draft"
            QSA_COMPRESSED = "qsa_compressed"

        class Entry:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class Group:
            def __init__(self, entries):
                self.entries = entries
                self.entry_map = {entry.name: entry for entry in entries}

        class HostPool:
            def __init__(self, size, dcp_size=1):
                self.size = int(size)
                self.logical_size = self.size * dcp_size

        class Controller:
            def __init__(self, *args, **kwargs):
                calls["controller"].update(kwargs)

        class QSAHost:
            def __init__(self, *args, **kwargs):
                self.args, self.kwargs = args, kwargs

            @staticmethod
            def bytes_per_full_token(pools):
                return 4 * len(pools)

        class MambaHost:
            def __init__(self, *args, **kwargs):
                self.args, self.kwargs = args, kwargs

        class TensorStub:
            def numel(self):
                return 4096

            def element_size(self):
                return 2

        def build_kv_host_pool(**kwargs):
            calls["kv_kwargs"].update(kwargs)
            # Convert the assembler's GB budget back to physical KV slots.
            physical_token_bytes = 32 / kwargs.get("dcp_size", 1)
            pool = HostPool(
                kwargs["host_size"] * 1e9 / physical_token_bytes,
                dcp_size=kwargs.get("dcp_size", 1),
            )
            pool.page_size = kwargs["page_size"]
            return pool

        def build_entry(**kwargs):
            entry = Entry(**kwargs)
            calls["entries"].append(entry)
            return entry

        def build_draft_host_pool(**kwargs):
            calls["draft_kwargs"] = kwargs
            return HostPool(kwargs["host_size"] * 1e9 / 16)

        class Memory:
            hicache_size = 10.0
            hicache_ratio = 1.0
            hicache_mem_layout = "page_first"
            hicache_write_policy = "write_through"
            hicache_io_backend = "kernel"

        target = types.SimpleNamespace(
            head_dim=2, head_num=2, layer_num=4, size=128,
            store_dtype=types.SimpleNamespace(itemsize=2),
            get_kv_size_bytes=lambda: (1024, 1024),
        )
        draft = types.SimpleNamespace(
            head_dim=2, head_num=2, layer_num=1, size=128,
            store_dtype=types.SimpleNamespace(itemsize=2),
            get_kv_size_bytes=lambda: (256, 256),
            qsa_compressed_k_buffer_pool=[TensorStub()],
        )
        draft.full_kv_pool = draft
        qsa = types.SimpleNamespace(qsa_compressed_k_buffer_pool=[TensorStub()])
        mamba_allocator = types.SimpleNamespace(alloc=lambda n: n, free=lambda n: n)
        params = types.SimpleNamespace(
            req_to_token_pool=types.SimpleNamespace(mamba_allocator=mamba_allocator),
            mtp_draft_device_pools=[draft], page_size=64,
            token_to_kv_pool_allocator=object(), tp_cache_group=object(),
            attn_cp_cache_group=None, attn_tp_cache_group=None, pp_cache_group=None,
        )
        namespace = {
            "Any": Any, "Callable": Callable, "Optional": Optional,
            "CacheInitParams": object, "ServerArgs": object,
            "os": os, "PoolName": PoolName, "QSACompressedPoolHost": QSAHost,
            "MambaPoolHost": MambaHost, "HostPoolGroup": Group,
            "HybridCacheController": Controller,
            "build_kv_host_pool": build_kv_host_pool,
            "build_pool_entry": build_entry,
            "_build_mha_mla_host_pool": build_draft_host_pool,
            "_get_allocator_type": lambda: "pinned",
            "get_parallel": lambda: types.SimpleNamespace(
                dcp_enabled=True, attn_dcp_size=2, attn_dcp_rank=0
            ),
            "get_memory": lambda: Memory(),
        }
        exec(compile(ast.fix_missing_locations(ast.Module(body=[mapping_helper, node], type_ignores=[])), str(ASSEMBLER), "exec"), namespace)
        old = os.environ.get("SGLANG_QSA_DCP")
        os.environ["SGLANG_QSA_DCP"] = "1"
        try:
            group, _controller = namespace["build_hybrid_mamba_stack"](
                params=params, server_args=types.SimpleNamespace(hicache_host_memory_mode="") , kv_pool=target,
                mamba_pool=types.SimpleNamespace(get_kv_size_bytes=lambda: 0),
                qsa_pool=qsa, full_layer_mapping={0: 0, 1: 1, 2: 2, 3: 3},
                mamba_layer_mapping={4: 0}, load_cache_event=None,
                storage_backend=None, use_mla=False,
            )
        finally:
            if old is None:
                os.environ.pop("SGLANG_QSA_DCP", None)
            else:
                os.environ["SGLANG_QSA_DCP"] = old

        entries = group.entry_map
        self.assertEqual(set(entries), {"kv", "mamba", "draft", "qsa_compressed"})
        self.assertEqual(entries["kv"].layer_mapping, {0: 0, 1: 1, 2: 2, 3: 3})
        self.assertEqual(entries["kv"].transfer_layer_num, 5)
        self.assertEqual(entries["kv"].packed_draft_device_pools, ())
        self.assertEqual(entries["draft"].layer_mapping, {0: 0})
        self.assertEqual(entries["draft"].transfer_layer_num, 1)
        self.assertEqual(entries["qsa_compressed"].layer_mapping, {0: 0, 1: 1, 2: 2, 3: 3, 5: 4})
        self.assertEqual(entries["qsa_compressed"].transfer_layer_num, 6)
        self.assertEqual(entries["qsa_compressed"].packed_draft_device_pools, (draft,))
        self.assertEqual(calls["controller"]["transfer_layer_num"], 5)
        # 10 GB total; zero Mamba bytes leave the full budget for KV/QSA.
        expected_target_bytes_per_token = 2 * 2 * 4 * 2 * 2
        expected_draft_bytes_per_token = 2 * 2 * 1 * 2 * 2
        # The target's four QSA bytes split in half; draft QSA keeps four.
        expected_host_tokens = int(10e9 // (expected_target_bytes_per_token / 2 + expected_draft_bytes_per_token + 6))
        self.assertEqual(entries["kv"].host_pool.logical_size, expected_host_tokens)
        self.assertEqual(entries["draft"].host_pool.size, expected_host_tokens)
        self.assertAlmostEqual(calls["draft_kwargs"]["host_to_device_ratio"], expected_host_tokens / draft.size)
        self.assertTrue(calls["draft_kwargs"]["replicated_virtual"])
        self.assertEqual(calls["draft_kwargs"]["page_size"], params.page_size)
        self.assertAlmostEqual(calls["kv_kwargs"]["host_size"], expected_host_tokens * expected_target_bytes_per_token / 2e9)
        self.assertAlmostEqual(calls["draft_kwargs"]["host_size"], expected_host_tokens * expected_draft_bytes_per_token / 1e9)

    def test_mamba_strategy_executes_all_pages_sidecar_policy(self):
        tree = ast.parse(ASSEMBLER.read_text())
        strategy = next(
            item for item in tree.body
            if isinstance(item, ast.ClassDef) and item.name == "_MambaStrategy"
        )
        build = next(item for item in strategy.body if isinstance(item, ast.FunctionDef) and item.name == "build")
        calls = {}

        class PoolName:
            KV = "kv"
            MAMBA = "mamba"
            DRAFT = "draft"
            QSA_COMPRESSED = "qsa_compressed"

        class ComponentType:
            FULL = "full"
            MAMBA = "mamba"

        class PoolHitPolicy:
            ALL_PAGES = "all_pages"

        class SidecarPoolSpec:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class Result:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class Group:
            entry_map = {"kv": object(), "mamba": object(), "draft": object(), "qsa_compressed": object()}

            def get_pool(self, name):
                return self.entry_map[name]

        def build_stack(**kwargs):
            calls["stack_kwargs"] = kwargs
            return Group(), object()

        namespace = {
            "StackStrategy": object,
            "PoolName": PoolName,
            "ComponentType": ComponentType,
            "PoolHitPolicy": PoolHitPolicy,
            "SidecarPoolSpec": SidecarPoolSpec,
            "StackBuildResult": Result,
            "build_hybrid_mamba_stack": build_stack,
            "_evict_mamba_for_device_alloc": lambda cache, n: n,
        }
        exec(compile(ast.fix_missing_locations(ast.Module(body=[strategy], type_ignores=[])), str(ASSEMBLER), "exec"), namespace)
        target_pool = types.SimpleNamespace(layer_num=4)
        kvcache = types.SimpleNamespace(
            full_attention_layer_id_mapping={0: 0, 1: 1, 2: 2, 3: 3},
            full_kv_pool=target_pool,
            use_mla=False,
        )
        params = types.SimpleNamespace(
            req_to_token_pool=types.SimpleNamespace(
                mamba_map={4: 0}, mamba_pool=object()
            )
        )
        kvcache.qsa_compressed_k_buffer_pool = []
        result = namespace["_MambaStrategy"]().build(
            cache=object(), kvcache=kvcache, params=params,
            server_args=object(), load_cache_event=None,
        )
        self.assertEqual(result.transfer_layer_num, 5)
        self.assertEqual(
            [(spec.pool_name, spec.indices_from_pool, spec.hit_policy) for spec in result.sidecars],
            [
                (PoolName.DRAFT, PoolName.KV, PoolHitPolicy.ALL_PAGES),
                (PoolName.QSA_COMPRESSED, PoolName.KV, PoolHitPolicy.ALL_PAGES),
            ],
        )


if __name__ == "__main__":
    unittest.main()
