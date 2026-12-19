"""Opt-in checks for native INT3 scratch aliasing, chunking, and graph replay."""

from __future__ import annotations

import gc
import json
import os
from typing import Any, Callable

import torch


class _StrictWorkspace(dict):
    strict_capacity = True


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _alias_workspace(rows: int, topk: int, hidden: int, intermediate: int,
                     dtype: torch.dtype, device: torch.device) -> tuple[dict, torch.Tensor]:
    routes = rows * topk
    size13 = routes * (2 * intermediate)
    size2 = routes * hidden
    backing = torch.empty(max(size13, size2), dtype=torch.float32, device=device)
    return {
        "native_partial13": backing[:size13].view(1, routes, 2 * intermediate),
        "native_partial2": backing[:size2].view(1, routes, hidden),
    }, backing


def _inputs(rows: int, hidden: int, topk: int, experts: int,
            dtype: torch.dtype, device: torch.device, seed: int):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((rows, hidden), generator=generator, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    ids = torch.arange(rows * topk, dtype=torch.int32, device=device)
    ids = ids.remainder(experts).view(rows, topk)
    weights = torch.full(
        (rows, topk), 1.0 / topk, dtype=torch.float32, device=device
    )
    return x, weights, ids


def _call(native_fn: Callable, layer: Any, x: torch.Tensor, weights: torch.Tensor,
          ids: torch.Tensor, workspace: dict, inplace: bool) -> torch.Tensor:
    scheme = layer._sglang_int3_scheme
    return native_fn(
        x, layer.w13_weight_packed, layer.w2_weight_packed,
        layer.w13_weight_scale, layer.w2_weight_scale, weights, ids,
        workspace=workspace, inplace=inplace, activation="silu",
        global_num_experts=scheme._local_experts,
    )


def _comparison(left: torch.Tensor, right: torch.Tensor) -> tuple[bool, float]:
    equal = torch.equal(left, right)
    delta = (left.float() - right.float()).abs()
    max_delta = torch.nan_to_num(delta, nan=float("inf")).max().item()
    return equal, float(max_delta)


def _warn(message: str, **details: Any) -> None:
    print("WARN int3_storage_diagnostic " + message + " " +
          json.dumps(details, sort_keys=True), flush=True)


def _run_reference_checks(layer: Any, production_ws: dict, topk: int,
                          chunk_enabled: bool, normal_inplace: bool,
                          native_fn: Callable, chunk_fn: Callable | None) -> None:
    scheme = layer._sglang_int3_scheme
    hidden = int(scheme._hidden_size)
    intermediate = int(scheme._intermediate_size)
    experts = int(scheme._local_experts)
    dtype = scheme._params_dtype
    device = layer.w13_weight_packed.device
    modes = list(dict.fromkeys((False, bool(normal_inplace), True)))
    results = []

    for rows, seed in ((513, 513), (1030, 1030)):
        x, weights, ids = _inputs(rows, hidden, topk, experts, dtype, device, seed)
        for inplace in modes:
            baseline_ws: dict = {}  # no strict capacity: allocate separate scratch
            baseline_x = x.clone() if inplace else x
            baseline = _call(native_fn, layer, baseline_x, weights, ids,
                             baseline_ws, inplace)
            _sync(device)

            alias_ws, alias_backing = _alias_workspace(
                rows, topk, hidden, intermediate, dtype, device
            )
            alias_x = x.clone() if inplace else x
            aliased = _call(native_fn, layer, alias_x, weights, ids,
                            alias_ws, inplace)
            _sync(device)
            equal, delta = _comparison(baseline, aliased)
            results.append({"rows": rows, "inplace": inplace,
                            "comparison": "separate_vs_alias", "exact": equal,
                            "max_delta": delta})
            if not equal:
                _warn("separate and aliased scratch differ", rows=rows,
                      inplace=inplace, max_delta=delta)

            if chunk_enabled and chunk_fn is not None:
                chunk_storage, chunk_backing = _alias_workspace(
                    512, topk, hidden, intermediate, dtype, device
                )
                # Warm every production buffer as a plain dict first. In particular,
                # out-of-place calls must allocate native_output before strict mode.
                warm_x = x[:512]
                warm = _call(native_fn, layer, warm_x, weights[:512], ids[:512],
                             chunk_storage, False)
                _sync(device)
                del warm, warm_x
                chunk_ws = _StrictWorkspace(chunk_storage)
                chunk_x = x.clone() if inplace else x
                chunked = chunk_fn(
                    native_fn, chunk_x, layer.w13_weight_packed,
                    layer.w2_weight_packed, layer.w13_weight_scale,
                    layer.w2_weight_scale, weights, ids,
                    workspace=chunk_ws, inplace=inplace, activation="silu",
                    global_num_experts=experts,
                )
                _sync(device)
                equal, delta = _comparison(baseline, chunked)
                results.append({"rows": rows, "inplace": inplace,
                                "comparison": "separate_vs_chunked_alias",
                                "exact": equal, "max_delta": delta})
                if not equal:
                    _warn("separate and chunked scratch differ", rows=rows,
                          inplace=inplace, max_delta=delta)
                del chunked, chunk_x, chunk_ws, chunk_backing

            del baseline, baseline_x, baseline_ws, aliased, alias_x
            del alias_ws, alias_backing
        del x, weights, ids

    print("SGLANG_INT3_STORAGE_DIAGNOSTIC " +
          json.dumps({"rows": [513, 1030], "modes": modes,
                      "chunk_enabled": chunk_enabled, "comparisons": results},
                     sort_keys=True), flush=True)


def _run_graph_check(layer: Any, production_ws: dict, topk: int,
                     native_fn: Callable) -> None:
    scheme = layer._sglang_int3_scheme
    hidden = int(scheme._hidden_size)
    experts = int(scheme._local_experts)
    dtype = scheme._params_dtype
    device = layer.w13_weight_packed.device
    if device.type != "cuda":
        return
    x, weights, ids = _inputs(96, hidden, topk, experts, dtype, device, 96)
    ref = _call(native_fn, layer, x, weights, ids, {}, False)
    _sync(device)
    # Warm every operation and route buffer before graph capture.
    _call(native_fn, layer, x, weights, ids, production_ws, False)
    _sync(device)
    pointers_before = {name: tensor.data_ptr()
                       for name, tensor in production_ws.items()
                       if isinstance(tensor, torch.Tensor)}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = _call(native_fn, layer, x, weights, ids,
                          production_ws, False)
    graph.replay()
    _sync(device)
    pointers_after = {name: tensor.data_ptr()
                      for name, tensor in production_ws.items()
                      if isinstance(tensor, torch.Tensor)}
    equal, delta = _comparison(ref, graph_out)
    stable = pointers_before == pointers_after
    record = {"rows": 96, "exact": equal, "max_delta": delta,
              "workspace_pointers_stable": stable,
              "output_pointer_matches_workspace":
                  graph_out.data_ptr() == production_ws["native_output"].data_ptr()}
    if not equal or not stable or not record["output_pointer_matches_workspace"]:
        _warn("CUDA graph check differs or changes workspace pointers", **record)
    else:
        print("SGLANG_INT3_STORAGE_GRAPH " + json.dumps(record, sort_keys=True),
              flush=True)
    del graph, graph_out, ref, x, weights, ids
    _sync(device)


def run_native_storage_diagnostic(layer: Any, production_ws: dict, topk: int,
                                  chunk_enabled: bool, normal_inplace: bool) -> None:
    """Run temporary correctness checks without replacing production buffers."""
    try:
        print("SGLANG_FEATURE int3_storage_diagnostic " +
              json.dumps({"enabled": True, "rows": [513, 1030],
                          "graph_rows": 96, "chunk_enabled": chunk_enabled},
                         sort_keys=True), flush=True)
        from .native_int3.native_int3 import int3_moe
        chunk_fn = None
        if chunk_enabled:
            from .workspace import chunked_native_moe
            chunk_fn = chunked_native_moe
        _run_reference_checks(layer, production_ws, topk, chunk_enabled,
                              normal_inplace, int3_moe, chunk_fn)
        gc.collect()
        if layer.w13_weight_packed.device.type == "cuda":
            torch.cuda.synchronize(layer.w13_weight_packed.device)
            torch.cuda.empty_cache()
        _run_graph_check(layer, production_ws, topk, int3_moe)
    except Exception as exc:
        _warn("diagnostic could not complete", error=repr(exc))
    finally:
        if layer.w13_weight_packed.device.type == "cuda":
            try:
                torch.cuda.synchronize(layer.w13_weight_packed.device)
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as exc:
                _warn("temporary buffer cleanup was incomplete", error=repr(exc))


__all__ = ["run_native_storage_diagnostic"]
