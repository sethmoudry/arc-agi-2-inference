from __future__ import annotations

import ast
import importlib.util
import os
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
PATCHER_PATH = VENDOR / "apply_host_embedding_patch.py"
HELPER_PATH = VENDOR / "host_token_embedding_helper.py"
FROZEN_ARCHIVE = (
    Path(os.environ["SGLANG_PHASE2_ARCHIVE"])
    if os.environ.get("SGLANG_PHASE2_ARCHIVE")
    else Path("")
)
SYNTHETIC_MODEL_SOURCE = (
    "import os\n"
    "def _allocate_pinned_table(shape, dtype): return None\n"
    "def _gather_ple_embedding_from_pinned_kernel(*args, **kwargs): return None\n"
    "class _StubModel:\n"
    "    def _build_embed_tokens(self, config):\n"
    '        shared_weight = getattr(self, "_shared_embed_weight", None)\n'
    "        return shared_weight\n"
).encode("utf-8")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


patcher = load_module("host_embedding_installer", PATCHER_PATH)
helper = load_module("host_embedding_helper", HELPER_PATH)


class TestHostTokenEmbeddingPatch(unittest.TestCase):
    def test_site_path_wins_over_an_incomplete_nested_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            site=Path(temp)/'site-packages'
            model=site/'sglang/srt/models/qwen4_exp.py'
            model.parent.mkdir(parents=True)
            model.write_text('# model source\n')
            (site/'site-packages/sglang/srt/speculative').mkdir(parents=True)
            self.assertEqual(patcher._site_packages(site),site.resolve())

    def test_current_source_patch_is_additive_idempotent_and_syntax_valid(self):
        original = SYNTHETIC_MODEL_SOURCE
        patched = patcher.patched_bytes(original)
        self.assertEqual(patcher.patched_bytes(patched), patched)
        text = patched.decode("utf-8")
        self.assertEqual(text.count(patcher.PATCH_MARKER), 1)
        self.assertIn('os.environ.get("SGLANG_HOST_TOKEN_EMBEDDING") == "1"', text)
        self.assertIn("_gather_ple_embedding_from_pinned_kernel", text)
        self.assertIn("shared_weight,", text)
        compile(text, "<synthetic_qwen4_exp>", "exec")
        compile(HELPER_PATH.read_text(), str(HELPER_PATH), "exec")

    def test_install_copies_helper_and_keeps_source_unchanged_on_second_run(self):
        with tempfile.TemporaryDirectory() as temp:
            site = Path(temp) / "site-packages"
            model_dir = site / "sglang" / "srt" / "models"
            model_dir.mkdir(parents=True)
            (model_dir / "qwen4_exp.py").write_bytes(SYNTHETIC_MODEL_SOURCE)
            path, changed = patcher.install(site)
            self.assertTrue(changed)
            self.assertTrue(path.exists())
            self.assertEqual(
                (model_dir / "qwen4_exp_host_embedding.py").read_bytes(),
                HELPER_PATH.read_bytes(),
            )
            first = path.read_bytes()
            _, changed_again = patcher.install(site)
            self.assertFalse(changed_again)
            self.assertEqual(path.read_bytes(), first)

    def test_frozen_runtime_source_accepts_late_overlay(self):
        if not FROZEN_ARCHIVE.is_file():
            self.skipTest("exp537 frozen runtime source archive is not available")
        with tarfile.open(FROZEN_ARCHIVE, "r:gz") as archive:
            frozen = archive.extractfile("sglang/srt/models/qwen4_exp.py")
            self.assertIsNotNone(frozen)
            source = frozen.read()
        patched = patcher.patched_bytes(source)
        self.assertEqual(patcher.patched_bytes(patched), patched)
        self.assertIn(b"_exp528_shared_embed_weight", source)
        self.assertIn(patcher.PATCH_MARKER.encode(), patched)
        compile(patched.decode("utf-8"), "frozen_qwen4_exp.py", "exec")

    def test_mapped_bf16_lookup_matches_full_embedding_at_shard_boundaries(self):
        vocab_size, hidden, tp_size, pad_multiple = 130, 5, 4, 64
        padded_vocab = ((vocab_size + pad_multiple - 1) // pad_multiple) * pad_multiple
        rows_per_rank = padded_vocab // tp_size
        full = torch.arange(vocab_size * hidden, dtype=torch.float32).reshape(
            vocab_size, hidden
        ).to(torch.bfloat16)
        ids = torch.tensor(
            [[0, 47, 48, 95, 96, 129], [0, 0, 48, 96, 129, 0]],
            dtype=torch.int64,
        )

        rank_outputs = []
        for rank in range(tp_size):
            padded_start = rank * rows_per_rank
            padded_end = padded_start + rows_per_rank
            start = min(padded_start, vocab_size)
            end = min(padded_end, vocab_size)
            local = torch.zeros((rows_per_rank, hidden), dtype=torch.bfloat16)
            if end > start:
                local[: end - start].copy_(full[start:end])

            # The normal loader leaves padded vocab rows at zero.
            self.assertTrue(torch.equal(local[end - start :], torch.zeros_like(local[end - start :])))
            rank_outputs.append(helper.host_lookup_reference(local, ids, start, end))

        combined = torch.stack(rank_outputs).sum(dim=0)
        expected = torch.nn.functional.embedding(ids, full)
        self.assertTrue(torch.equal(combined, expected))

    def test_shard_mask_hides_nonzero_padding_rows(self):
        weight = torch.tensor(
            [[1, 2], [3, 4], [999, 999], [777, 777]], dtype=torch.bfloat16
        )
        ids = torch.tensor([6, 7, 8, 9, 10], dtype=torch.int64)
        result = helper.host_lookup_reference(weight, ids, 6, 8)
        expected = torch.tensor(
            [[1, 2], [3, 4], [0, 0], [0, 0], [0, 0]], dtype=torch.bfloat16
        )
        self.assertTrue(torch.equal(result, expected))

    def test_target_loader_owns_shared_host_parameter(self):
        class LoaderModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("weight", None)

            def weight_loader(self, param, loaded):
                param.data.copy_(loaded)

        source = nn.Parameter(torch.empty((3, 2), dtype=torch.bfloat16), requires_grad=False)
        target = LoaderModule()
        host = torch.empty((3, 2), dtype=torch.bfloat16)
        target_weight = helper.bind_host_parameter(
            target, source, host_weight=host
        )
        checkpoint = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.bfloat16)
        target_weight.weight_loader(target_weight, checkpoint)
        self.assertIs(target_weight.weight_loader.__self__, target)
        self.assertTrue(torch.equal(target_weight, checkpoint))

        draft = LoaderModule()
        draft_weight = helper.bind_host_parameter(
            draft, source, shared_weight=target_weight
        )
        self.assertIs(draft.weight, target.weight)
        self.assertIs(draft_weight, target_weight)
        self.assertIs(draft_weight.weight_loader.__self__, target)
        self.assertEqual(draft_weight.dtype, torch.bfloat16)
        self.assertEqual(draft_weight.device.type, "cpu")

    def test_host_module_forward_and_draft_alias_use_the_same_parameter(self):
        def add_module(name: str, **attributes):
            module = ModuleType(name)
            if name in {"sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.quantization", "sglang.srt.distributed", "sglang.srt.distributed.device_communicators", "sglang.srt.utils"}:
                module.__path__ = []
            for key, value in attributes.items():
                setattr(module, key, value)
            sys.modules[name] = module
            return module

        class FakeUnquantizedEmbeddingMethod:
            pass

        class FakeVocabParallelEmbedding(nn.Module):
            def __init__(self, vocab_size=4, hidden_size=2):
                super().__init__()
                self.quant_method = FakeUnquantizedEmbeddingMethod()
                self.num_embeddings = vocab_size
                self.org_vocab_size = vocab_size
                self.padding_size = 64
                self.num_added_embeddings = 0
                self.use_presharded_weights = False
                self.org_vocab_size_padded = vocab_size
                self.num_embeddings_padded = vocab_size
                self.shard_indices = SimpleNamespace(
                    org_vocab_start_index=0, org_vocab_end_index=vocab_size
                )
                self.embedding_dim = hidden_size
                self.num_embeddings_per_partition = vocab_size
                self.num_org_embeddings_per_partition = vocab_size
                self.num_added_embeddings_per_partition = 0
                self.tp_size = 1
                self.use_attn_tp_group = False
                self.output_dtype = None
                self.register_parameter(
                    "weight",
                    nn.Parameter(
                        torch.empty((vocab_size, hidden_size), dtype=torch.bfloat16),
                        requires_grad=False,
                    ),
                )

            def weight_loader(self, param, loaded):
                param.data.copy_(loaded)

        add_module("sglang")
        add_module("sglang.srt")
        add_module("sglang.srt.layers")
        add_module("sglang.srt.layers.quantization")
        add_module("sglang.srt.distributed")
        add_module("sglang.srt.distributed.device_communicators")
        add_module("sglang.srt.utils")
        add_module("triton", next_power_of_2=lambda value: value)
        add_module(
            "sglang.srt.distributed",
            get_tp_group=lambda: None,
            tensor_model_parallel_all_reduce=lambda value: value,
        )
        add_module(
            "sglang.srt.distributed.device_communicators.pynccl_allocator",
            use_symmetric_memory=lambda *args, **kwargs: mock.MagicMock(),
        )
        add_module(
            "sglang.srt.layers.communicator",
            get_attn_tp_context=lambda: SimpleNamespace(input_scattered=False),
        )
        add_module(
            "sglang.srt.layers.dp_attention",
            attn_tp_all_reduce=lambda value: value,
            is_allocation_symmetric=lambda: False,
        )
        add_module(
            "sglang.srt.layers.vocab_parallel_embedding",
            VocabParallelEmbedding=FakeVocabParallelEmbedding,
        )
        add_module(
            "sglang.srt.layers.quantization.unquant",
            UnquantizedEmbeddingMethod=FakeUnquantizedEmbeddingMethod,
        )
        add_module(
            "sglang.srt.utils.async_probe",
            maybe_detect_oob=lambda *args, **kwargs: None,
        )

        helper._EMBEDDING_TYPE = None
        allocator = lambda shape, dtype: torch.empty(shape, dtype=dtype)
        with (
            mock.patch.dict("os.environ", {"SGLANG_HOST_TOKEN_EMBEDDING": "1"}),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(helper, "_report_feature"),
            mock.patch.object(helper, "_feature_count"),
        ):
            target = helper.maybe_build_host_token_embedding(
                lambda: FakeVocabParallelEmbedding(),
                None,
                allocator,
                lambda *args, **kwargs: None,
            )
            self.assertIsNotNone(target)
            values = torch.tensor(
                [[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.bfloat16
            )
            target.weight.weight_loader(target.weight, values)
            ids = torch.tensor([[0, 2], [3, 1]], dtype=torch.int64)
            self.assertTrue(torch.equal(target(ids), torch.nn.functional.embedding(ids, values)))

            draft = helper.maybe_build_host_token_embedding(
                lambda: FakeVocabParallelEmbedding(),
                target.weight,
                allocator,
                lambda *args, **kwargs: None,
            )
            self.assertIsNotNone(draft)
            self.assertIs(draft.weight, target.weight)
            self.assertIs(draft.weight.weight_loader.__self__, target)
        helper._EMBEDDING_TYPE = None

    def test_forward_path_has_no_cpu_copy_or_python_gpu_sync(self):
        source = HELPER_PATH.read_text()
        tree = ast.parse(source)
        methods = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "gather"
        ]
        self.assertEqual(len(methods), 1)
        body = ast.get_source_segment(source, methods[0]) or ""
        for forbidden in (".cpu(", ".item(", ".tolist(", ".synchronize("):
            self.assertNotIn(forbidden, body)
        self.assertIn("self._gather_kernel", body)
        self.assertIn("flat_ids", body)


if __name__ == "__main__":
    unittest.main()
