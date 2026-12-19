"""Opt-in, pre-KV INT3 MoE workspace reservation for the pinned runtime."""

from __future__ import annotations

import os
import json
import threading
import time
from typing import Any

import torch


class PersistentWorkspace(dict):
    """Fixed-capacity CUDA buffers shared by sequential MoE layer calls."""

    strict_capacity = True

    def reserve(self, name: str, shape: tuple[int, ...], dtype, device) -> None:
        self[name] = torch.empty(shape, dtype=dtype, device=device)

    @property
    def allocated_bytes(self) -> int:
        return sum(t.untyped_storage().nbytes() for t in {t.untyped_storage().data_ptr(): t for t in self.values()}.values())


_LOCK = threading.Lock()
_WORKSPACES: dict[str, PersistentWorkspace] = {}


def _topk_values(model: Any, int3_layers: list[Any]) -> list[int]:
    values: set[int] = set()
    names = ("top_k", "topk", "num_experts_per_tok", "num_experts_per_token")
    config = getattr(model, "config", None)
    model_config = getattr(model, "model_config", None)
    for root in (
        model,
        config,
        getattr(config, "text_config", None),
        model_config,
        getattr(model_config, "hf_config", None),
        getattr(getattr(model_config, "hf_config", None), "text_config", None),
    ):
        if root is None:
            continue
        for name in names:
            value = getattr(root, name, None)
            if type(value) is int and value > 0:
                values.add(value)
    for layer in int3_layers:
        for root in (layer, getattr(layer, "router", None), getattr(layer, "gate", None)):
            if root is None:
                continue
            for name in names:
                value = getattr(root, name, None)
                if type(value) is int and value > 0:
                    values.add(value)
    return sorted(values)


def reserve_persistent_workspace(model: Any, max_chunk: int = 2048,
                                 max_running: int = 32) -> dict[str, Any]:
    """Allocate INT3 scratch before KV sizing. The feature is disabled by default."""
    if os.environ.get("SGLANG_INT3_PERSISTENT_WORKSPACE") != "1":
        return {"enabled": False, "reason": "feature flag is off", "allocated_bytes": 0}
    if type(max_chunk) is not int or max_chunk <= 0 or type(max_running) is not int or max_running <= 0:
        raise ValueError("max_chunk and max_running must be positive integers")

    layers = [m for m in model.modules() if getattr(m, "_sglang_int3_scheme", None) is not None]
    if not layers:
        return {"enabled": True, "reason": "no INT3 layers", "allocated_bytes": 0, "buffers": 0}
    topks = _topk_values(model, layers)
    if not topks:
        raise RuntimeError("INT3 workspace reservation needs the model's routed top-k value")
    topk = max(topks)
    backend = os.environ.get("SGLANG_INT3_BACKEND", "native").lower()
    chunk_enabled = backend == "native" and os.environ.get("SGLANG_INT3_PREFILL_CHUNK_512") == "1"
    alias_enabled = backend == "native" and os.environ.get("SGLANG_INT3_ALIAS_PARTIALS") == "1"
    if chunk_enabled:
        max_chunk = min(max_chunk, 512)
    max_m = max(max_chunk, max_running)
    max_routes = max_m * topk
    if backend not in ("native", "triton"):
        raise ValueError(f"unsupported INT3 backend for workspace reservation: {backend}")

    first = layers[0]
    scheme = first._sglang_int3_scheme
    hidden = int(scheme._hidden_size)
    intermediate = int(scheme._intermediate_size)
    experts = max(int(m._sglang_int3_scheme._local_experts) for m in layers)
    dtype = scheme._params_dtype
    device = first.w13_weight_packed.device
    if dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError(f"unsupported INT3 activation dtype for workspace: {dtype}")

    # The native kernels use split_k=1. The Triton path needs the same split
    # for both maximum prefill and decode shapes to share one fixed buffer.
    from .int3_kernels import padded_route_capacity, resolve_tuning
    if backend == "native":
        split = 1
    else:
        prefill_split = resolve_tuning(max_chunk, hidden, topk=topk)["split_k"]
        decode_split = resolve_tuning(max_running, hidden, topk=topk)["split_k"]
        if prefill_split != decode_split:
            raise RuntimeError(
                f"INT3 prefill/decode split_k differs ({prefill_split}/{decode_split}); "
                "a separate decode workspace is required"
            )
        split = prefill_split
    route_capacity = padded_route_capacity(max_routes, experts, 16)
    ws = PersistentWorkspace()
    if backend == "native":
        specs = {
            "native_output": ((max_m, hidden), dtype),
            "native_partial13": ((1, max_routes, 2 * intermediate), torch.float32),
            "native_partial2": ((1, max_routes, hidden), torch.float32),
            "native_activated": ((max_routes, intermediate), dtype),
        }
    else:
        specs = {
            "moe_output": ((max_m, hidden), dtype),
            "w13_partial": ((split, max_routes, 2 * intermediate), torch.float32),
            "w2_partial": ((split, max_routes, hidden), torch.float32),
            "moe_activation": ((max_routes, intermediate), dtype),
        }
    specs.update({
        "route_counts": ((experts,), torch.int32),
        "route_cursors": ((experts,), torch.int32),
        "route_starts": ((experts,), torch.int32),
        "route_sorted": ((route_capacity,), torch.int32),
        "route_experts": ((route_capacity // 16,), torch.int32),
        "route_total": ((1,), torch.int32),
    })
    if backend == "native" and alias_enabled:
        shape13, _ = specs.pop("native_partial13")
        shape2, _ = specs.pop("native_partial2")
        size13, size2 = torch.Size(shape13).numel(), torch.Size(shape2).numel()
        backing = torch.empty(max(size13, size2), dtype=torch.float32, device=device)
        ws["native_partial13"] = backing[:size13].view(shape13)
        ws["native_partial2"] = backing[:size2].view(shape2)
    for name, (shape, buffer_dtype) in specs.items():
        ws.reserve(name, shape, buffer_dtype, device)
    if backend == "native" and alias_enabled:
        feature_start("int3_alias_partials", {"allocated_bytes": ws.allocated_bytes})
    if backend == "native" and chunk_enabled:
        feature_start("int3_prefill_chunk_512", {"rows": max_chunk})
    key = str(device)
    with _LOCK:
        _WORKSPACES[key] = ws
    return {
        "enabled": True,
        "backend": backend,
        "buffers": len(ws),
        "allocated_bytes": ws.allocated_bytes,
        "max_chunk": max_chunk,
        "max_running": max_running,
        "topk": topk,
        "max_routes": max_routes,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "route_capacity": route_capacity,
        "device": key,
    }


def persistent_workspace_for_device(device: torch.device) -> PersistentWorkspace | None:
    if os.environ.get("SGLANG_INT3_PERSISTENT_WORKSPACE") != "1":
        return None
    with _LOCK:
        return _WORKSPACES.get(str(device))


__all__ = ["PersistentWorkspace", "reserve_persistent_workspace", "persistent_workspace_for_device"]


_FEATURES: dict[str, dict[str, Any]] = {}
_FEATURE_LOCK = threading.Lock()

def feature_start(name: str, details: dict[str, Any]) -> None:
    with _FEATURE_LOCK:
        if name in _FEATURES:
            return
        state = {"count": 0}
        _FEATURES[name] = state
        print("SGLANG_FEATURE " + name + " " + json.dumps(details, sort_keys=True), flush=True)
        def report():
            while True:
                time.sleep(60)
                print("SGLANG_FEATURE_COUNTER " + name + " " + json.dumps(state, sort_keys=True), flush=True)
        threading.Thread(target=report, daemon=True).start()

def feature_count(name: str, count: int = 1) -> None:
    state = _FEATURES.get(name)
    if state is not None:
        state["count"] += count

def chunked_native_moe(fn, x, w13, w2, s13, s2, weights, ids, **kwargs):
    """Run independent token rows in bounded calls while retaining their routes."""
    if os.environ.get("SGLANG_INT3_PREFILL_CHUNK_512") != "1" or x.shape[0] <= 512:
        feature_count("int3_alias_partials")
        return fn(x, w13, w2, s13, s2, weights, ids, **kwargs)
    result = x if kwargs.get("inplace", False) else torch.empty_like(x)
    for start in range(0, x.shape[0], 512):
        end = min(start + 512, x.shape[0])
        part = fn(x[start:end], w13, w2, s13, s2, weights[start:end], ids[start:end], **kwargs)
        if not kwargs.get("inplace", False):
            result[start:end].copy_(part)
        feature_count("int3_prefill_chunk_512")
        feature_count("int3_alias_partials")
    return result
