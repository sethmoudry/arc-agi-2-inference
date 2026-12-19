"""Run the shipped initializer with CPU stubs and real module-scope imports."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "patch/files/sglang/srt/model_executor/model_runner.py"


class RunnerInitializeTests(unittest.TestCase):
    def run_initializer(self, flag, draft):
        tree = ast.parse(SOURCE.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelRunner")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "initialize")
        # Import os only if the actual module imports it at module scope.
        # A local import in __init__ cannot supply initialize's global lookup.
        imports = [n for n in tree.body if isinstance(n, ast.Import)
                   and any(alias.name == "os" for alias in n.names)]
        calls = []
        state = {"dtype_ready": False}

        def warmup(runner):
            self.assertTrue(state["dtype_ready"])
            self.assertFalse(runner.is_draft_worker)
            calls.append("warmup")

        def configure_dtype():
            state["dtype_ready"] = True
            calls.append("dtype")

        class Runner:
            def __getattr__(self, name):
                if name.startswith(("init_", "maybe_")) or name == "load_model":
                    return lambda: calls.append(name)
                raise AttributeError(name)

        runner = Runner()
        runner.is_draft_worker = draft
        runner.model = object()
        runner.model_config = object()
        runner.server_args = object()
        runner.ps = SimpleNamespace(moe_ep_size=4, moe_ep_rank=0)
        runner.spec_algorithm = object()
        runner.is_hybrid_swa = False
        runner.remote_instance_weight_transporter = SimpleNamespace(
            maybe_register_and_publish_weight_info=lambda: calls.append("publish_metadata")
        )
        runner.configure_kv_cache_dtype = configure_dtype
        namespace = {
            "ExpertLocationUpdater": object, "create_sampler": object,
            "prepare_moe_topk": lambda **kwargs: None,
            "disable_routed_experts_capture_for_draft": lambda model: calls.append("draft_capture_off"),
            "resolve_layer_indices": lambda **kwargs: SimpleNamespace(start_layer=0, end_layer=48),
            "adjust_hybrid_swa_layer_ids": lambda **kwargs: None,
            "torch": SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: calls.append("empty_cache"))),
            "logger": logging.getLogger("sglang_pair_split.runner.test"),
        }
        module = ast.Module(body=[*imports, method], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
        fake_warmup_module = SimpleNamespace(warmup_qsa_dcp=warmup)
        with patch.dict(os.environ, {"SGLANG_QSA_DCP": flag}), patch.dict(
            sys.modules, {"sglang.srt.layers.attention.qsa.dcp_kernels": fake_warmup_module}
        ):
            namespace["initialize"](runner)
        return calls

    def test_target_initializer_imports_os_and_warms_after_dtype(self):
        calls = self.run_initializer("1", False)
        self.assertEqual(calls.count("warmup"), 1)
        self.assertEqual(calls.count("empty_cache"), 1)
        self.assertLess(calls.index("dtype"), calls.index("warmup"))

    def test_flag_off_initializer_does_not_warm_or_touch_cuda(self):
        calls = self.run_initializer("0", False)
        self.assertNotIn("warmup", calls)
        self.assertNotIn("empty_cache", calls)

    def test_draft_initializer_keeps_replicated_pool_and_skips_warmup(self):
        calls = self.run_initializer("1", True)
        self.assertIn("draft_capture_off", calls)
        self.assertNotIn("warmup", calls)
        self.assertNotIn("empty_cache", calls)


if __name__ == "__main__":
    unittest.main()
