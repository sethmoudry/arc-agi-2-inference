"""Execute the real HiCache compatibility gate before any GPU import."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def load_compatibility_gate(patched=True):
    path = ROOT / ("patch/files" if patched else "tests/fixtures/base") / "sglang/srt/server_args.py"
    tree = ast.parse(path.read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("_validate_pair_split_qsa_dcp", "_pair_split_qsa_mtp_hicache_enabled")]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ServerArgs")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_resolve_hicache_dcp_compatibility")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    namespace = {"os": os, "resolving_view": lambda owner: owner.cfg,
                 "logger": logging.getLogger("sglang_pair_split.compat.test")}
    module = ast.Module(body=[future, *functions, method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[method.name]


def supported_case():
    cfg = SimpleNamespace(
        enable_hierarchical_cache=True, dcp_size=2,
        hicache_storage_backend=None, enable_lmcache=False, enable_hisparse=False,
        tp_size=4, pp_size=1, dp_size=1, page_size=32, dcp_comm_backend="a2a",
        speculative_algorithm="NEXTN", speculative_num_steps=2,
        speculative_eagle_topk=1, speculative_num_draft_tokens=3,
        speculative_draft_model_path="/workspace/draft",
        speculative_draft_model_quantization="compressed-tensors",
        kv_cache_dtype="fp8_e4m3", speculative_draft_kv_cache_dtype="fp8_e4m3",
    )
    text = SimpleNamespace(
        num_attention_heads=24, head_dim=256, indexer_n_heads=4,
        indexer_kv_heads=1, indexer_head_dim=128,
        indexer_compress_ratio=4, indexer_budget=2048,
    )
    model = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"]),
        hf_text_config=text, get_total_num_kv_heads=lambda: 2,
    )
    return cfg, model


class HiCacheCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = staticmethod(load_compatibility_gate())
        cls.baseline = staticmethod(load_compatibility_gate(False))

    def owner(self, cfg=None, model=None, mla=False):
        if cfg is None:
            cfg, model = supported_case()
        return SimpleNamespace(cfg=cfg, get_model_config=lambda: model,
                               use_mla_backend=lambda: mla)

    def test_real_gate_accepts_nextn_before_alias_and_eagle_after_alias(self):
        for algorithm in ("NEXTN", "EAGLE"):
            cfg, model = supported_case()
            cfg.speculative_algorithm = algorithm
            owner = self.owner(cfg, model)
            with patch.dict(os.environ, {"SGLANG_QSA_DCP": "1"}):
                with self.assertRaisesRegex(NotImplementedError, "only supports DSPARK"):
                    self.baseline(owner)
                with self.assertLogs("sglang_pair_split.compat.test", level="INFO") as logs:
                    self.current(owner)
                self.assertIn("separate MTP2 draft host pool", " ".join(logs.output))

    def test_flag_off_keeps_the_exact_previous_exception(self):
        owner = self.owner()
        # A flag-off configuration must not cause a new model-config read.
        owner.get_model_config = lambda: self.fail("flag-off model read")
        for value in ("0", "true", "01", ""):
            with patch.dict(os.environ, {"SGLANG_QSA_DCP": value}):
                messages = []
                for gate in (self.baseline, self.current):
                    with self.assertRaises(NotImplementedError) as context:
                        gate(owner)
                    messages.append(str(context.exception))
                self.assertEqual(*messages)

    def test_other_algorithms_and_mtp_shapes_still_fail(self):
        changes = (
            ("speculative_algorithm", "EAGLE3"),
            ("speculative_algorithm", "STANDALONE"),
            ("speculative_algorithm", "DFLASH"),
            ("speculative_algorithm", "NGRAM"),
            ("speculative_num_steps", 3),
            ("speculative_eagle_topk", 2),
            ("speculative_num_draft_tokens", 5),
            ("speculative_draft_model_path", None),
            ("speculative_draft_model_quantization", "awq"),
            ("kv_cache_dtype", "fp4"),
            ("speculative_draft_kv_cache_dtype", "mxfp8"),
        )
        for name, value in changes:
            with self.subTest(name=name, value=value):
                cfg, model = supported_case()
                setattr(cfg, name, value)
                with patch.dict(os.environ, {"SGLANG_QSA_DCP": "1"}):
                    with self.assertRaises(NotImplementedError):
                        self.current(self.owner(cfg, model))

    def test_only_the_supported_qsa_geometry_is_allowed(self):
        for name, value in (("indexer_budget", 8192), ("indexer_compress_ratio", 8),
                            ("num_attention_heads", 48), ("head_dim", 128)):
            cfg, model = supported_case()
            setattr(model.hf_text_config, name, value)
            with patch.dict(os.environ, {"SGLANG_QSA_DCP": "1"}):
                with self.assertRaises(NotImplementedError):
                    self.current(self.owner(cfg, model))
        cfg, model = supported_case()
        model.hf_config.architectures = ["OtherForCausalLM"]
        with patch.dict(os.environ, {"SGLANG_QSA_DCP": "1"}):
            with self.assertRaisesRegex(ValueError, "Qwen4-Exp"):
                self.current(self.owner(cfg, model))

    def test_storage_lmcache_and_hisparse_guards_remain(self):
        for name, value, text in (
            ("hicache_storage_backend", "file", "L3"),
            ("enable_lmcache", True, "LMCache"),
            ("enable_hisparse", True, "HiSparse"),
        ):
            cfg, model = supported_case()
            setattr(cfg, name, value)
            with patch.dict(os.environ, {"SGLANG_QSA_DCP": "1"}):
                with self.assertRaisesRegex(NotImplementedError, text):
                    self.current(self.owner(cfg, model))

    def test_existing_mla_dspark_path_is_unchanged(self):
        for algorithm in (None, "DSPARK"):
            cfg, model = supported_case()
            cfg.speculative_algorithm = algorithm
            with patch.dict(os.environ, {"SGLANG_QSA_DCP": "0"}):
                self.baseline(self.owner(cfg, model, mla=True))
                self.current(self.owner(cfg, model, mla=True))
                for gate in (self.baseline, self.current):
                    with self.assertRaisesRegex(NotImplementedError, "only supported for MLA"):
                        gate(self.owner(cfg, model, mla=False))

    def test_hicache_off_and_dcp_one_return_before_model_access(self):
        for name, value in (("enable_hierarchical_cache", False), ("dcp_size", 1)):
            cfg, model = supported_case()
            setattr(cfg, name, value)
            owner = self.owner(cfg, model)
            owner.get_model_config = lambda: self.fail("inactive model read")
            with patch.dict(os.environ, {"SGLANG_QSA_DCP": "1"}):
                self.current(owner)


if __name__ == "__main__":
    unittest.main()
