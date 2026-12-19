"""Bound multimodal encoder batches and return per-image owned tensors."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import torch


MAX_ITEMS_ENV = "SGLANG_MM_ENCODER_MAX_ITEMS"


def _max_items() -> int:
    raw_value = os.environ.get(MAX_ITEMS_ENV, "0")
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{MAX_ITEMS_ENV} must be an integer") from error
    if value < 0:
        raise ValueError(f"{MAX_ITEMS_ENV} must be zero or positive")
    return value


def _token_counts(values, expected_items: int) -> list[int]:
    counts = list(values)
    if len(counts) != expected_items:
        raise ValueError("token_counts must have one entry per image")
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("token_counts must contain nonnegative integers")
    return counts


def _flatten_features(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim < 2:
        raise ValueError("encoder output tensors must have at least two dimensions")
    return tensor.reshape(-1, tensor.shape[-1])


def _owned_image_outputs(encoded, counts: list[int]) -> list[torch.Tensor]:
    if isinstance(encoded, torch.Tensor):
        flattened = _flatten_features(encoded)
        if flattened.shape[0] != sum(counts):
            raise ValueError("encoder output row count differs from token_counts")
        outputs = []
        start = 0
        for count in counts:
            end = start + count
            outputs.append(flattened[start:end].clone())
            start = end
        return outputs

    if not isinstance(encoded, (list, tuple)) or len(encoded) != len(counts):
        raise TypeError("encoder must return a tensor or one tensor per image")
    outputs = []
    for tensor, count in zip(encoded, counts):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("per-image encoder outputs must be tensors")
        flattened = _flatten_features(tensor)
        if flattened.shape[0] != count:
            raise ValueError("per-image encoder output row count differs from token_counts")
        outputs.append(flattened.clone())
    return outputs


def encode_bounded_images(
    encode: Callable[[Sequence], object],
    items: Sequence,
    token_counts: Sequence[int],
):
    """Encode image items in bounded batches and return independent outputs.

    With the feature off, this function calls ``encode(items)`` once and returns
    its exact result. With a positive item cap, it calls ``encode`` on ordered
    chunks and returns one owned 2D tensor per image. Owned tensors do not keep
    the encoder's full concatenated output alive in an embedding cache.
    """
    max_items = _max_items()
    if max_items == 0:
        return encode(items)

    image_items = list(items)
    counts = _token_counts(token_counts, len(image_items))
    outputs: list[torch.Tensor] = []
    for start in range(0, len(image_items), max_items):
        end = min(start + max_items, len(image_items))
        encoded = encode(image_items[start:end])
        outputs.extend(_owned_image_outputs(encoded, counts[start:end]))
        # Drop this microbatch before the next encoder call.
        encoded = None
    return outputs
