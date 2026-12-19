import importlib.util
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
sys.path.insert(0, str(VENDOR))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


profile = _load("qwen4_mm_deferral_profile", VENDOR / "apply_profiled_pre_kv_hooks.py")
probe = _load("qwen4_mm_deferral_probe", VENDOR / "pre_kv_probe.py")


_MM_SCHEDULE_FIXTURE = '''import torch

def _can_skip_pre_embed_feature_move(data_embedding_func):
    owner = getattr(data_embedding_func, "__self__", None)
    if owner is None:
        return False
    if getattr(data_embedding_func, "__name__", None) not in (
        "get_image_feature",
        "get_video_feature",
    ):
        return False
    return owner.__class__.__name__ in {
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "KimiK25ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
    }

def _move_items_to_device(items, device):
    for item in items:
        if isinstance(item.feature, torch.Tensor) and item.feature.device != device:
            item.feature = item.feature.to(device, non_blocking=True)

def cache_all_misses(data_embedding_func, miss_items, token_counts):
    if miss_items:
        all_miss_embedding = data_embedding_func(miss_items)
    return all_miss_embedding

def cache_by_item(data_embedding_func, miss_item_list, miss_items):
    if miss_item_list:
        all_miss_embedding = data_embedding_func(miss_item_list)
    return all_miss_embedding
'''


class FakeTensor:
    def __init__(self, value, device="cpu"):
        self.value = value
        self.device = device

    def to(self, device=None, non_blocking=None):
        return FakeTensor(self.value, device)


def _composed_mm_namespace(monkeypatch, enabled):
    monkeypatch.setenv("SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE", "1" if enabled else "0")
    source = profile.compose_mm_schedule_source(_MM_SCHEDULE_FIXTURE)
    torch = ModuleType("torch")
    torch.Tensor = FakeTensor
    monkeypatch.setitem(__import__("sys").modules, "torch", torch)
    logs = []
    namespace = {"os": os, "logger": SimpleNamespace(warning=lambda message: logs.append(message)),
                 "branch_logs": logs}
    exec(source, namespace)
    return namespace


def test_qwen4_defers_raw_image_move_only_when_flag_is_on(monkeypatch):
    observed = []

    def run(enabled):
        namespace = _composed_mm_namespace(monkeypatch, enabled)
        items = [SimpleNamespace(feature=FakeTensor(f"image-{i}")) for i in range(2)]

        class Qwen4ExpForConditionalGeneration:
            def get_image_feature(self, image_items):
                observed.append([item.feature.device for item in image_items])
                return [item.feature.value for item in image_items]

        model = Qwen4ExpForConditionalGeneration()
        encode = model.get_image_feature
        if not namespace["_can_skip_pre_embed_feature_move"](encode):
            namespace["_move_items_to_device"](items, "cuda")
        return encode(items)

    moved = run(False)
    deferred = run(True)

    assert moved == deferred == ["image-0", "image-1"]
    assert observed == [["cuda", "cuda"], ["cpu", "cpu"]]


def test_qwen3_baseline_keeps_existing_deferred_move(monkeypatch):
    namespace = _composed_mm_namespace(monkeypatch, False)

    class Qwen3VLForConditionalGeneration:
        def get_image_feature(self, items):
            return items

    model = Qwen3VLForConditionalGeneration()
    assert namespace["_can_skip_pre_embed_feature_move"](model.get_image_feature) is True


def test_qwen4_branch_emits_one_native_activation_marker(monkeypatch):
    namespace = _composed_mm_namespace(monkeypatch, True)

    class Qwen4ExpForConditionalGeneration:
        def get_image_feature(self, items):
            return items

    model = Qwen4ExpForConditionalGeneration()
    check = namespace["_can_skip_pre_embed_feature_move"]
    assert check(model.get_image_feature) is True
    assert check(model.get_image_feature) is True
    assert namespace["branch_logs"] == [
        "SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE active=true"
    ]


def test_pinned_scheduler_composition_bounds_both_encoder_miss_paths():
    composed = profile.compose_mm_schedule_source(_MM_SCHEDULE_FIXTURE)
    assert profile.MM_SCHEDULE_SHA == (
        "170472d1d852a400de32713a3017eb07aa0e2c0bd8e5a6c4daa333221cf77244"
    )
    assert composed.count("_encode_mm_misses(") == 3
    assert "SGLANG_MM_ENCODER_MAX_ITEMS" in composed
    assert "Qwen4ExpForConditionalGeneration" in composed


def test_profile_probe_leaves_only_raw_feature_on_cpu_when_flag_is_on(monkeypatch):
    monkeypatch.setenv("SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE", "1")
    feature = FakeTensor("raw")
    item = SimpleNamespace(
        feature=feature,
        precomputed_embeddings=FakeTensor("embedding"),
        model_specific_data={"position": FakeTensor("position")},
    )
    mm_inputs = SimpleNamespace(mm_items=[item])
    torch = SimpleNamespace(is_tensor=lambda value: isinstance(value, FakeTensor))

    probe._move_native_mm_inputs_to_device(mm_inputs, "cuda", torch)

    assert item.feature is feature
    assert item.feature.device == "cpu"
    assert item.precomputed_embeddings.device == "cuda"
    assert item.model_specific_data["position"].device == "cuda"


def test_profile_probe_keeps_default_raw_feature_move(monkeypatch):
    monkeypatch.delenv("SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE", raising=False)
    item = SimpleNamespace(
        feature=FakeTensor("raw"),
        precomputed_embeddings=FakeTensor("embedding"),
        model_specific_data={},
    )
    mm_inputs = SimpleNamespace(mm_items=[item])
    torch = SimpleNamespace(is_tensor=lambda value: isinstance(value, FakeTensor))

    probe._move_native_mm_inputs_to_device(mm_inputs, "cuda", torch)

    assert item.feature.device == "cuda"
