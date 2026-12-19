"""Pinned-host token embedding helpers for the Qwen4-Exp overlay."""

from __future__ import annotations

import json
import os
import threading
from contextlib import nullcontext
from typing import Callable

import torch
from torch import nn
import torch.nn.functional as F


_FEATURE_LOCK = threading.Lock()
_FEATURE_STATE: dict[str, int] = {}
_FEATURE_STARTED = False
_FEATURE_REPORTED = False
_EMBEDDING_TYPE = None


def host_lookup_reference(
    weight: torch.Tensor,
    input_ids: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
) -> torch.Tensor:
    """CPU reference for the mapped-host BF16 lookup and shard mask."""
    output_shape = (*input_ids.shape, weight.shape[-1])
    flat_ids = input_ids.reshape(-1).to(dtype=torch.long)
    in_range = (flat_ids >= vocab_start) & (flat_ids < vocab_end)
    local_ids = torch.where(in_range, flat_ids - vocab_start, 0)
    values = F.embedding(local_ids, weight)
    values = torch.where(in_range.unsqueeze(-1), values, torch.zeros_like(values))
    return values.reshape(output_shape)


def bind_host_parameter(
    module: nn.Module,
    source_weight: torch.Tensor,
    host_weight: torch.Tensor | None = None,
    shared_weight: nn.Parameter | None = None,
) -> nn.Parameter:
    """Bind a fresh host Parameter or alias an existing target Parameter.

    A new Parameter gets the wrapper's weight loader. A shared Parameter keeps
    the loader that belongs to the target embedding, which owns the checkpoint
    load.
    """
    if shared_weight is not None:
        module.register_parameter("weight", shared_weight)
        return shared_weight

    if host_weight is None:
        raise ValueError("host_weight is required for a new host embedding")
    parameter = nn.Parameter(host_weight, requires_grad=False)
    for name, value in vars(source_weight).items():
        setattr(parameter, name, value)
    parameter.weight_loader = module.weight_loader
    parameter._sglang_host_token_embedding = True
    module.register_parameter("weight", parameter)
    return parameter


def _report_feature(details: dict[str, object], active: bool) -> None:
    global _FEATURE_STARTED, _FEATURE_REPORTED
    with _FEATURE_LOCK:
        if not _FEATURE_REPORTED:
            _FEATURE_REPORTED = True
            payload = dict(details, enabled=active)
            print(
                "SGLANG_FEATURE host_token_embedding "
                + json.dumps(payload, sort_keys=True),
                flush=True,
            )
        if not active or _FEATURE_STARTED:
            return
        _FEATURE_STARTED = True
        _FEATURE_STATE.update(calls=0, rows=0, shared_aliases=0)

    def report() -> None:
        while True:
            threading.Event().wait(60)
            with _FEATURE_LOCK:
                snapshot = dict(_FEATURE_STATE)
            print(
                "SGLANG_COUNTER host_token_embedding "
                + json.dumps(snapshot, sort_keys=True),
                flush=True,
            )

    threading.Thread(target=report, daemon=True).start()


def _feature_count(*, calls: int = 0, rows: int = 0, shared_aliases: int = 0) -> None:
    if not _FEATURE_STARTED:
        return
    with _FEATURE_LOCK:
        _FEATURE_STATE["calls"] += calls
        _FEATURE_STATE["rows"] += rows
        _FEATURE_STATE["shared_aliases"] += shared_aliases


def _host_embedding_type():
    global _EMBEDDING_TYPE
    if _EMBEDDING_TYPE is not None:
        return _EMBEDDING_TYPE

    from sglang.srt.distributed import get_tp_group, tensor_model_parallel_all_reduce
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.layers.communicator import get_attn_tp_context
    from sglang.srt.layers.dp_attention import (
        attn_tp_all_reduce,
        is_allocation_symmetric,
    )
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    class Qwen4ExpHostTokenEmbedding(VocabParallelEmbedding):
        """BF16 vocab shard that reads from one stable pinned host mapping."""

        _COPIED_ATTRIBUTES = (
            "quant_config",
            "enable_tp",
            "use_attn_tp_group",
            "tp_size",
            "num_embeddings",
            "org_vocab_size",
            "padding_size",
            "num_added_embeddings",
            "use_presharded_weights",
            "org_vocab_size_padded",
            "num_embeddings_padded",
            "shard_indices",
            "embedding_dim",
            "num_embeddings_per_partition",
            "num_org_embeddings_per_partition",
            "num_added_embeddings_per_partition",
            "output_dtype",
        )

        def __init__(
            self,
            embedding: VocabParallelEmbedding,
            *,
            allocate_pinned: Callable,
            gather_kernel: Callable,
            shared_weight: nn.Parameter | None = None,
        ) -> None:
            nn.Module.__init__(self)
            for name in self._COPIED_ATTRIBUTES:
                if hasattr(embedding, name):
                    setattr(self, name, getattr(embedding, name))
            source_weight = embedding.weight
            if shared_weight is None:
                host_weight = allocate_pinned(
                    tuple(source_weight.shape), torch.bfloat16
                )
            else:
                host_weight = None

            # The unquantized loader has no embedding post-load work. Setting
            # this to None keeps the generic loader from staging the host table
            # onto the GPU.
            self.quant_method = None
            self._gather_kernel = gather_kernel
            bind_host_parameter(
                self,
                source_weight,
                host_weight=host_weight,
                shared_weight=shared_weight,
            )
            self._block_d = __import__("triton").next_power_of_2(self.embedding_dim)

        def allocate_output(self, shape, device):
            allocation_context = (
                use_symmetric_memory(
                    get_tp_group(), disabled=not is_allocation_symmetric()
                )
                if self.tp_size > 1
                else nullcontext()
            )
            with allocation_context, torch.inference_mode(False):
                return torch.empty(shape, dtype=torch.bfloat16, device=device)

        def gather(self, input_ids: torch.Tensor) -> torch.Tensor:
            if not input_ids.is_cuda:
                return host_lookup_reference(
                    self.weight,
                    input_ids,
                    self.shard_indices.org_vocab_start_index,
                    self.shard_indices.org_vocab_end_index,
                )

            output_shape = (*input_ids.shape, self.embedding_dim)
            output = self.allocate_output(output_shape, input_ids.device)
            flat_ids = input_ids.reshape(-1).long()
            if not flat_ids.numel():
                return output

            self._gather_kernel[(flat_ids.numel(),)](
                self.weight.data_ptr(),
                0,
                flat_ids,
                output,
                embedding_dim=self.embedding_dim,
                tp_vocab_start=self.shard_indices.org_vocab_start_index,
                tp_vocab_end=self.shard_indices.org_vocab_end_index,
                is_fp8=False,
                is_int8=False,
                BLOCK_D=self._block_d,
            )
            return output

        def reduce(self, output: torch.Tensor) -> torch.Tensor:
            if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
                if self.use_attn_tp_group:
                    return attn_tp_all_reduce(output)
                return tensor_model_parallel_all_reduce(output)
            return output

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            from sglang.srt.utils.async_probe import maybe_detect_oob

            maybe_detect_oob(
                input_ids, 0, self.num_embeddings, "VocabParallelEmbedding input id"
            )
            _feature_count(calls=1, rows=input_ids.numel())
            return self.reduce(self.gather(input_ids))

    _EMBEDDING_TYPE = Qwen4ExpHostTokenEmbedding
    return _EMBEDDING_TYPE


def maybe_build_host_token_embedding(
    embedding_factory: Callable[[], nn.Module],
    shared_weight: nn.Parameter | None,
    allocate_pinned: Callable,
    gather_kernel: Callable,
) -> nn.Module | None:
    """Return the host-backed module when the opt-in path can run safely."""
    if os.environ.get("SGLANG_HOST_TOKEN_EMBEDDING") != "1":
        return None

    shared_host_weight = bool(
        shared_weight is not None
        and getattr(shared_weight, "_sglang_host_token_embedding", False)
    )
    details: dict[str, object] = {
        "storage": "pinned_host_bf16_mapped",
        "weight_bytes": 0,
        "draft_sharing_enabled": os.environ.get("SGLANG_DRAFT_SHARED_DENSE") == "1",
        "lm_head": "gpu",
    }

    def fallback(reason: str) -> None:
        print("WARN host_token_embedding " + reason, flush=True)
        _report_feature(dict(details, fallback=reason), active=False)

    if shared_weight is not None and not shared_host_weight:
        # This is the existing shared GPU parameter path. Leave it unchanged.
        return None
    if not shared_host_weight and not torch.cuda.is_available():
        fallback("CUDA is unavailable; using the regular GPU embedding")
        return None

    try:
        with torch.device("meta"):
            embedding = embedding_factory()
        weight = shared_weight if shared_host_weight else embedding.weight
        if tuple(embedding.weight.shape) != tuple(weight.shape):
            fallback("target and draft embedding shard shapes differ")
            return None
        if weight.dtype != torch.bfloat16:
            fallback("token embedding dtype is not BF16; using the regular embedding")
            return None
        if getattr(embedding, "num_added_embeddings", 0):
            fallback("added vocabulary rows are unsupported; using the regular embedding")
            return None

        from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod

        if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
            fallback("quantized token embeddings are unsupported; using the regular embedding")
            return None

        details["weight_bytes"] = weight.numel() * weight.element_size()
        details["shard_rows"] = int(weight.shape[0])
        details["shared_parameter"] = shared_host_weight
        embedding_type = _host_embedding_type()
        module = embedding_type(
            embedding,
            allocate_pinned=allocate_pinned,
            gather_kernel=gather_kernel,
            shared_weight=weight if shared_host_weight else None,
        )
    except Exception as exc:
        fallback(f"pinned host setup failed ({type(exc).__name__}); using the regular embedding")
        return None

    _report_feature(details, active=True)
    if shared_host_weight:
        _feature_count(shared_aliases=1)
    return module


__all__ = [
    "bind_host_parameter",
    "host_lookup_reference",
    "maybe_build_host_token_embedding",
]
