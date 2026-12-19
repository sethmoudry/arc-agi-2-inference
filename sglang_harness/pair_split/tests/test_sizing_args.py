"""CPU checks for pair_split argument gates and QSA pool sizing."""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_function(relative_path: str, function_name: str, namespace: dict):
    source_path = ROOT / "patch/files/sglang/srt" / relative_path
    tree = ast.parse(source_path.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    )
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace[function_name]


class PairSplitSizingArgsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qsa_layout = staticmethod(load_function(
            "mem_cache/qsa_kv_pool.py",
            "_qsa_compressed_layout",
            {"ValueError": ValueError},
        ))
        cls.qsa_ring_size = staticmethod(load_function(
            "mem_cache/qsa_kv_pool.py",
            "qsa_pending_ring_size",
            {},
        ))
        cls.scale_qsa_cell = staticmethod(load_function(
            "model_executor/pool_configurator.py",
            "_scale_qsa_indexer_cell_size",
            {"ValueError": ValueError},
        ))
        cls.draft_cell_size = staticmethod(load_function(
            "model_executor/pool_configurator.py",
            "_qsa_draft_cell_size_per_target_row",
            {},
        ))
        server_args_path = ROOT / "patch/files/sglang/srt/server_args.py"
        tree = ast.parse(server_args_path.read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_validate_pair_split_qsa_dcp"
        )
        cls.validate_args = staticmethod(load_function_from_node(
            function,
            server_args_path,
            {"os": os, "Any": Any, "ValueError": ValueError},
        ))

    def test_logical_compressed_capacity_uses_widened_virtual_slots(self):
        size = 120_000
        off_capacity, off_page = self.qsa_layout(
            size=size, page_size=32, compress_ratio=4, dcp_size=1
        )
        on_capacity, on_page = self.qsa_layout(
            size=size, page_size=32, compress_ratio=4, dcp_size=2
        )
        self.assertEqual(off_capacity, 30_008)
        self.assertEqual(off_page, 8)
        self.assertEqual(on_capacity, 60_016)
        self.assertEqual(on_page, 16)
        # The draft pool receives an already widened size and page. Its local
        # DCP scale is one, so it equals the target's logical capacity.
        # The target stores half that capacity; the draft stores all of it.
        draft_capacity, draft_page = self.qsa_layout(
            size=size * 2, page_size=64, compress_ratio=4, dcp_size=1
        )
        self.assertEqual((draft_capacity, draft_page), (on_capacity, on_page))
        self.assertEqual(self.qsa_ring_size(4, 5), 8)

    def test_qsa_cell_prices_split_target_indexer(self):
        self.assertEqual(self.scale_qsa_cell(768, 2), 768)
        self.assertEqual(self.scale_qsa_cell(0, 2), 0)
        with self.assertRaisesRegex(ValueError, "DCP size of 2"):
            self.scale_qsa_cell(768, 1)

    def test_mtp_draft_cell_counts_its_widened_pool_and_own_dtype(self):
        # Use the actual shipped QSA byte estimator for this model geometry.
        path = ROOT / "patch/files/sglang/srt/mem_cache/qsa_kv_pool.py"
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QSATokenToKVPool")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "qsa_bytes_per_token")
        method.decorator_list = []
        index_bytes = load_function("mem_cache/qsa_kv_pool.py", "_index_k_bytes", {"torch": torch})
        namespace = {"_index_k_bytes": index_bytes}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        qsa_per_layer = namespace["qsa_bytes_per_token"](
            SimpleNamespace(index_state_dtype=torch.bfloat16),
            kv_heads=1, head_dim=128, compress_ratio=4, num_layers=1,
        )
        self.assertEqual(qsa_per_layer, 64)
        # One BF16 draft layer uses 1,024 B main KV plus 64 B compressed KV.
        # Its virtual capacity is twice the target physical row count.
        bf16_draft = self.draft_cell_size(
            kv_heads=1,
            head_dim=256,
            v_head_dim=256,
            kv_element_size=2,
            qsa_index_bytes_per_layer=qsa_per_layer,
            draft_layers=1,
            dcp_size=2,
        )
        self.assertEqual(bf16_draft, 2_176)
        fp8_draft = self.draft_cell_size(
            kv_heads=1,
            head_dim=256,
            v_head_dim=256,
            kv_element_size=1,
            qsa_index_bytes_per_layer=qsa_per_layer,
            draft_layers=1,
            dcp_size=2,
        )
        self.assertEqual(fp8_draft, 1_152)
        self.assertEqual((6_144 + 768 + bf16_draft) // 2, 4_544)
        self.assertEqual((6_144 + 768 + fp8_draft) // 2, 4_032)

    def test_enabled_configuration_requires_the_complete_topology(self):
        model = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Qwen4ExpForConditionalGeneration"]
            ),
            get_total_num_kv_heads=lambda: 2,
        )
        valid = SimpleNamespace(
            dcp_size=2,
            tp_size=4,
            pp_size=1,
            dp_size=1,
            dcp_comm_backend="a2a",
            page_size=32,
        )
        previous = os.environ.get("SGLANG_QSA_DCP")
        try:
            os.environ["SGLANG_QSA_DCP"] = "1"
            self.assertIsNone(self.validate_args(valid, model))
            for field, bad_value in (
                ("dcp_size", 1),
                ("tp_size", 2),
                ("pp_size", 2),
                ("dp_size", 2),
                ("dcp_comm_backend", "ag_rs"),
                ("page_size", 64),
            ):
                args = SimpleNamespace(**vars(valid))
                setattr(args, field, bad_value)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    self.validate_args(args, model)

            bad_model = SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["OtherModel"]),
                get_total_num_kv_heads=lambda: 2,
            )
            with self.assertRaisesRegex(ValueError, "architecture"):
                self.validate_args(valid, bad_model)
        finally:
            if previous is None:
                os.environ.pop("SGLANG_QSA_DCP", None)
            else:
                os.environ["SGLANG_QSA_DCP"] = previous

    def test_configuration_is_unchanged_when_switch_is_off(self):
        previous = os.environ.pop("SGLANG_QSA_DCP", None)
        try:
            invalid = SimpleNamespace(
                dcp_size=7,
                tp_size=1,
                pp_size=3,
                dp_size=8,
                dcp_comm_backend="ag_rs",
                page_size=64,
            )
            model = SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["OtherModel"]),
                get_total_num_kv_heads=lambda: 17,
            )
            self.assertIsNone(self.validate_args(invalid, model))
        finally:
            if previous is not None:
                os.environ["SGLANG_QSA_DCP"] = previous


def load_function_from_node(node, source_path: Path, namespace: dict):
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace[node.name]


if __name__ == "__main__":
    unittest.main()
