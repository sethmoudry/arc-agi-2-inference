import gc
import importlib.util
import weakref
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "multimodal_encoder_budget_test", ROOT / "vendor" / "multimodal_encoder_budget.py")
budget = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(budget)


def _items_and_counts():
    counts = [2, 1, 3, 2, 1]
    items = [{"value": index + 1, "tokens": count}
             for index, count in enumerate(counts)]
    return items, counts


def test_tensor_encoder_is_chunked_in_order_and_returns_owned_images(monkeypatch):
    monkeypatch.setenv(budget.MAX_ITEMS_ENV, "2")
    items, counts = _items_and_counts()
    calls = []
    previous_outputs = []

    def encode(chunk):
        if previous_outputs:
            assert previous_outputs[-1]() is None
        calls.append([item["value"] for item in chunk])
        rows = [torch.full((item["tokens"], 3), item["value"], dtype=torch.float32)
                for item in chunk]
        encoded = torch.cat(rows).unsqueeze(0)
        previous_outputs.append(weakref.ref(encoded))
        return encoded

    outputs = budget.encode_bounded_images(encode, items, counts)
    gc.collect()

    assert calls == [[1, 2], [3, 4], [5]]
    assert [tuple(output.shape) for output in outputs] == [(2, 3), (1, 3), (3, 3), (2, 3), (1, 3)]
    assert [output[0, 0].item() for output in outputs] == [1, 2, 3, 4, 5]
    assert all(output.untyped_storage().nbytes() == output.numel() * output.element_size()
               for output in outputs)
    assert all(reference() is None for reference in previous_outputs)


def test_list_encoder_is_chunked_and_returns_owned_flat_images(monkeypatch):
    monkeypatch.setenv(budget.MAX_ITEMS_ENV, "2")
    items, counts = _items_and_counts()
    calls = []

    def encode(chunk):
        calls.append(len(chunk))
        return [torch.full((1, item["tokens"], 2), item["value"], dtype=torch.float64)
                for item in chunk]

    outputs = budget.encode_bounded_images(encode, items, counts)

    assert calls == [2, 2, 1]
    assert [tuple(output.shape) for output in outputs] == [(2, 2), (1, 2), (3, 2), (2, 2), (1, 2)]
    assert [output[0, 0].item() for output in outputs] == [1, 2, 3, 4, 5]
    assert len({output.untyped_storage().data_ptr() for output in outputs}) == len(outputs)


def test_disabled_feature_preserves_one_native_call_and_exact_return(monkeypatch):
    monkeypatch.setenv(budget.MAX_ITEMS_ENV, "0")
    items = [object(), object(), object()]
    native_result = object()
    calls = []

    def encode(argument):
        calls.append(argument)
        return native_result

    assert budget.encode_bounded_images(encode, items, token_counts=[]) is native_result
    assert calls == [items]


@pytest.mark.parametrize("raw_value", ["-1", "invalid", "1.5"])
def test_rejects_invalid_item_caps_before_encoder_call(monkeypatch, raw_value):
    monkeypatch.setenv(budget.MAX_ITEMS_ENV, raw_value)
    called = []
    with pytest.raises(ValueError, match=budget.MAX_ITEMS_ENV):
        budget.encode_bounded_images(lambda _items: called.append(True), ["image"], [1])
    assert called == []


def test_rejects_counts_and_encoder_rows_that_do_not_match(monkeypatch):
    monkeypatch.setenv(budget.MAX_ITEMS_ENV, "2")
    with pytest.raises(ValueError, match="one entry per image"):
        budget.encode_bounded_images(lambda items: torch.zeros((1, 2)), ["a", "b"], [1])
    with pytest.raises(ValueError, match="output row count"):
        budget.encode_bounded_images(lambda items: torch.zeros((1, 2)), ["a", "b"], [1, 1])
    with pytest.raises(ValueError, match="nonnegative integers"):
        budget.encode_bounded_images(lambda items: torch.zeros((1, 2)), ["a"], [True])
    with pytest.raises(ValueError, match="per-image encoder output row count"):
        budget.encode_bounded_images(lambda items: [torch.zeros((2, 2))], ["a"], [1])
