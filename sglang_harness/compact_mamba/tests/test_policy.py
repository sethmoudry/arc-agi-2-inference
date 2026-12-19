import ast
from enum import Enum
import importlib.util
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

try:
    from .source_helpers import ROOT, SRT, function
except ImportError:  # unittest discover imports test modules without a package.
    from source_helpers import ROOT, SRT, function


class PolicyTests(unittest.TestCase):
    def test_switch_is_exact_and_default_off(self):
        spec = importlib.util.spec_from_file_location("compact_mamba_test", SRT / "mem_cache/mamba_compact.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for value, expected in [(None, False), ("0", False), ("true", False), ("1", True)]:
            with patch.dict(os.environ, {}, clear=True):
                if value is not None:
                    os.environ["SGLANG_MAMBA_COMPACT_STATE"] = value
                self.assertEqual(module.compact_mamba_enabled(), expected)

    def test_supported_profile_and_rejections(self):
        validate = function("server_args.py", "_validate_mamba_compact_state", {"os": os, "is_cuda": lambda: True})
        valid = dict(uses_mamba_radix_cache=True, enable_hierarchical_cache=True,
                     disable_radix_cache=False, mamba_radix_cache_strategy="extra_buffer_lazy",
                     disable_overlap_schedule=False, hicache_write_policy="write_through",
                     hicache_host_memory_mode="auto", hicache_storage_backend=None,
                     enable_session_radix_cache=False, enable_int8_mamba_checkpoint=False,
                     disaggregation_mode="null", speculative_algorithm="NEXTN",
                     speculative_num_steps=2, speculative_eagle_topk=1,
                     speculative_num_draft_tokens=3)
        with patch.dict(os.environ, {"SGLANG_MAMBA_COMPACT_STATE": "1"}):
            validate(NS(**valid))
            validate(NS(**(valid | {"speculative_algorithm": "EAGLE"})))
            cpu_validate = function("server_args.py", "_validate_mamba_compact_state",
                                    {"os": os, "is_cuda": lambda: False})
            with self.assertRaisesRegex(ValueError, "CUDA"):
                cpu_validate(NS(**valid))
            invalid = dict(uses_mamba_radix_cache=False, enable_hierarchical_cache=False,
                           disable_radix_cache=True, mamba_radix_cache_strategy="no_buffer",
                           disable_overlap_schedule=True, hicache_write_policy="write_back",
                           hicache_host_memory_mode="buffer_only", hicache_storage_backend="file",
                           enable_session_radix_cache=True, enable_int8_mamba_checkpoint=True,
                           disaggregation_mode="decode", speculative_algorithm="NGRAM",
                           speculative_num_steps=3, speculative_eagle_topk=2,
                           speculative_num_draft_tokens=4)
            for name, value in invalid.items():
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "SGLANG_MAMBA_COMPACT_STATE"):
                    validate(NS(**(valid | {name: value})))
        with patch.dict(os.environ, {"SGLANG_MAMBA_COMPACT_STATE": "0"}):
            validate(NS())

    def test_persistent_prefix_lock_skips_only_mamba_and_preserves_skip_set(self):
        class ComponentType(Enum):
            MAMBA = 2
        for enabled in (False, True):
            calls = []
            marker = {ComponentType.MAMBA: {17}}
            def lock(node, **kwargs):
                calls.append((node, kwargs))
                return NS(skip_lock_node_ids=marker, swa_uuid_for_lock=99)
            adder = NS(tree_cache=NS(inc_lock_ref=lock), is_hybrid_swa=True,
                       is_hybrid_ssm_cache=True)
            req = NS(last_node=17, skip_lock_node_ids={"old": {8}})
            method = function("managers/schedule_policy.py", "_req_inc_lock_ref",
                              {"compact_mamba_enabled": lambda: enabled,
                               "ComponentType": ComponentType}, "PrefillAdder")
            method(adder, req)
            self.assertEqual(req.swa_uuid_for_lock, 99)
            if enabled:
                self.assertEqual(calls, [(17, {"skip_lock_components": (ComponentType.MAMBA,)})])
                self.assertIs(req.skip_lock_node_ids, marker)
            else:
                self.assertEqual(calls, [(17, {})])
                self.assertEqual(req.skip_lock_node_ids, {})


if __name__ == "__main__":
    unittest.main()
