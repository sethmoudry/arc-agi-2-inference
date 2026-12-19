import enum
import importlib.util
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from dataclasses import dataclass
from pathlib import Path

import torch

MODULE_PATH = Path(__file__).parents[1] / "vendor" / "profile_multimodal.py"
SPEC = importlib.util.spec_from_file_location("profile_multimodal", MODULE_PATH)
profile_multimodal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile_multimodal)


class Modality(enum.Enum):
    IMAGE = "image"


class MultimodalInputFormat(enum.Enum):
    NORMAL = "normal"


@dataclass
class MultimodalDataItem:
    modality: Modality
    hash: int | None = None
    pad_value: int | None = None
    offsets: list | None = None
    format: MultimodalInputFormat = MultimodalInputFormat.NORMAL
    feature: object = None
    precomputed_embeddings: object = None
    keep_device_embedding: bool = False
    model_specific_data: dict | None = None

    def is_image(self):
        return self.modality is Modality.IMAGE


@dataclass
class MultimodalInputs:
    mm_items: list
    padded_input_ids: list | None = None
    im_token_id: int | None = None
    im_start_id: int | None = None
    im_end_id: int | None = None
    slice_start_id: int | None = None
    slice_end_id: int | None = None
    video_token_id: int | None = None
    audio_token_id: int | None = None
    audio_start_id: int | None = None
    audio_end_id: int | None = None
    mrope_positions: object = None
    mrope_position_delta: object = None
    vision_position_ids: object = None
    media_nums_per_sample: object = None
    visible_frame_counts: object = None


def install_native_stubs():
    names = (
        "sglang", "sglang.srt", "sglang.srt.managers",
        "sglang.srt.managers.schedule_batch",
    )
    for name in names:
        sys.modules.setdefault(name, types.ModuleType(name))
    batch = sys.modules["sglang.srt.managers.schedule_batch"]
    batch.Modality = Modality
    batch.MultimodalInputFormat = MultimodalInputFormat
    batch.MultimodalDataItem = MultimodalDataItem
    batch.MultimodalInputs = MultimodalInputs


class ProfileMultimodalTests(unittest.TestCase):
    def test_registers_native_processor_package_before_lookup(self):
        calls = []
        profile_multimodal._register_native_processors(
            lambda package: calls.append(package)
        )
        self.assertEqual(
            calls,
            ["sglang.srt.multimodal.processors"],
        )

    def test_missing_padded_ids_use_native_qwen_vl_model_hook(self):
        models = types.ModuleType("sglang.srt.models")
        qwen3_vl = types.ModuleType("sglang.srt.models.qwen3_vl")

        class NativeModel:
            @staticmethod
            def pad_input_ids(model, input_ids, mm_inputs):
                self.assertIsInstance(model, object)
                self.assertEqual(input_ids, [11, 12])
                self.assertEqual(mm_inputs, "native-mm-inputs")
                return [11, 99]

        qwen3_vl.Qwen3VLForConditionalGeneration = NativeModel
        with patch.dict(sys.modules, {
            "sglang.srt.models": models,
            "sglang.srt.models.qwen3_vl": qwen3_vl,
        }):
            padded = profile_multimodal._pad_native_input_ids(
                [11, 12], "native-mm-inputs"
            )
        self.assertEqual(padded, [11, 99])

    def test_cpu_prep_sanitizes_gpu_only_server_flags(self):
        with patch.dict("os.environ", {
            "CUDA_VISIBLE_DEVICES": "",
            "SGLANG_MM_PREPROCESS_DEVICE": "cuda:0",
            "SGLANG_QSA_DCP": "1",
            "SGLANG_MAMBA_COMPACT_STATE": "1",
        }, clear=True):
            profile_multimodal._configure_cpu_prep_env()
            self.assertEqual(__import__("os").environ["SGLANG_MM_PREPROCESS_DEVICE"], "cpu")
            self.assertNotIn("SGLANG_QSA_DCP", __import__("os").environ)
            self.assertNotIn("SGLANG_MAMBA_COMPACT_STATE", __import__("os").environ)

    def test_cpu_prep_requires_hidden_cuda_devices(self):
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CUDA_VISIBLE_DEVICES"):
                profile_multimodal._configure_cpu_prep_env()

    def test_safe_fixture_load_rebuilds_native_types_and_shifts_offsets(self):
        install_native_stubs()
        items = []
        for i in range(7):
            items.append({
                "modality": "IMAGE", "hash": i + 1, "pad_value": 800 + i,
                "offsets": [(i * 10, i * 10 + 1)], "format": "NORMAL",
                "feature": torch.full((1, 2), i, dtype=torch.float32),
                "precomputed_embeddings": None, "keep_device_embedding": False,
                "model_specific_data": {"image_grid_thw": torch.tensor([[1, 2, 2]])},
            })
        payload = {
            "schema": profile_multimodal.SCHEMA,
            "case_id": "first-noise-case",
            "image_count": 7,
            "input_ids": torch.arange(32, dtype=torch.int64),
            "prompt_tokens": 32,
            "mm_inputs": {
                "items": items,
                "padded_input_ids": list(range(32)),
                "mrope_positions": torch.arange(96, dtype=torch.int64).reshape(3, 32),
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pt"
            torch.save(payload, path)
            loaded = profile_multimodal.load_profile_multimodal(
                path, prefix_offset=129055, chunk_tokens=32,
            )
        self.assertTrue(torch.equal(loaded["input_ids"], torch.arange(32)))
        self.assertIsInstance(loaded["mm_inputs"], MultimodalInputs)
        self.assertEqual(loaded["mm_inputs"].mm_items[0].offsets, [(129055, 129056)])
        self.assertEqual(loaded["mm_inputs"].mm_items[6].offsets, [(129115, 129116)])
        self.assertEqual(tuple(loaded["mrope_positions"].shape), (3, 32))
        expected_mrope = torch.arange(96, dtype=torch.int64).reshape(3, 32) + 129055
        self.assertTrue(torch.equal(loaded["mrope_positions"], expected_mrope))
        self.assertTrue(torch.equal(loaded["mm_inputs"].mrope_positions, expected_mrope))
        self.assertEqual(loaded["receipt"]["image_count"], 7)

    def test_safe_tree_rejects_custom_objects(self):
        with self.assertRaisesRegex(TypeError, "Unsupported multimodal fixture value"):
            profile_multimodal._cpu_tree(object(), torch)


if __name__ == "__main__":
    unittest.main()
