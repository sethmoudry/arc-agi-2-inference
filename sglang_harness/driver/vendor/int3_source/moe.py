"""SGLang method for packed Output B INT3 routed experts."""

from __future__ import annotations

import logging
import os
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import (
    CombineInput,
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.utils import set_weight_attrs

if TYPE_CHECKING:
    from compressed_tensors.quantization import QuantizationArgs


LOGGER = logging.getLogger(__name__)
GROUP_SIZE = 128


def packed_columns(columns: int) -> int:
    """Return the number of INT32 words for a packed three-bit row."""
    if type(columns) is not int or columns <= 0 or columns % GROUP_SIZE:
        raise ValueError("INT3 width must be a positive multiple of 128")
    return (columns // 32) * 3


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def local_expert_id(
    global_expert_id: int,
    *,
    global_num_experts: int,
    ep_size: int,
    ep_rank: int,
) -> int:
    """Map a contiguous global expert ID to its rank-local ID, or ``-1``."""
    values = (global_expert_id, global_num_experts, ep_size, ep_rank)
    if any(type(value) is not int for value in values):
        raise TypeError("expert ownership values must be integers")
    if global_num_experts <= 0 or ep_size <= 0 or global_num_experts % ep_size:
        raise ValueError("global experts must divide evenly across EP ranks")
    if not 0 <= ep_rank < ep_size:
        raise ValueError("EP rank is outside the EP group")
    if not 0 <= global_expert_id < global_num_experts:
        return -1
    local_count = global_num_experts // ep_size
    start = ep_rank * local_count
    end = start + local_count
    return global_expert_id - start if start <= global_expert_id < end else -1


def expert_map_for_rank(
    global_num_experts: int,
    ep_size: int,
    ep_rank: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build the global-to-local route map used when a dispatcher keeps IDs global."""
    local_count = global_num_experts // ep_size if ep_size > 0 else 0
    if global_num_experts <= 0 or ep_size <= 0 or global_num_experts % ep_size:
        raise ValueError("global experts must divide evenly across EP ranks")
    if not 0 <= ep_rank < ep_size:
        raise ValueError("EP rank is outside the EP group")
    mapping = torch.full(
        (global_num_experts,), -1, dtype=torch.int32, device=device
    )
    start = ep_rank * local_count
    mapping[start : start + local_count] = torch.arange(
        local_count, dtype=torch.int32, device=device
    )
    return mapping


def _local_physical_experts(layer: nn.Module, global_expert_id: int) -> list[int]:
    """Return this rank's local slots for one logical expert ID."""
    try:
        from sglang.srt.eplb.expert_location import (
            get_global_expert_location_metadata,
        )

        metadata = get_global_expert_location_metadata()
    except (ImportError, AttributeError):
        metadata = None

    if metadata is None:
        physical_ids = [global_expert_id]
    else:
        physical_ids = metadata.logical_to_all_physical(
            layer.layer_id, global_expert_id, require_global_experts=False
        )

    mapper = getattr(layer, "_map_global_expert_id_to_local_expert_id", None)
    if mapper is None:
        start = int(getattr(layer, "moe_ep_rank", 0)) * int(
            getattr(layer, "num_local_experts")
        )
        local_count = int(getattr(layer, "num_local_experts"))
        return [
            physical_id - start
            for physical_id in physical_ids
            if start <= physical_id < start + local_count
        ]

    return [
        local_id
        for physical_id in physical_ids
        if (local_id := int(mapper(int(physical_id)))) >= 0
        and local_id < int(getattr(layer, "num_local_experts"))
    ]


class SGLangINT3MoEScheme(CompressedTensorsMoEScheme):
    """Keep Output B weights packed and execute them with the native CUDA op."""

    load_up_proj_weight_first = False

    def __init__(self, quant_config, weight_quant: "QuantizationArgs"):
        self.quant_config = quant_config
        self.weight_quant = weight_quant
        self.backend = os.environ.get("SGLANG_INT3_BACKEND", "native").lower()
        if self.backend not in ("native", "triton"):
            raise ValueError("SGLANG_INT3_BACKEND must be 'native' or 'triton'")
        self._loaded: set[tuple[int, str, str]] = set()
        self._repacked: set[tuple[int, str]] = set()
        self._local_experts = 0
        self._hidden_size = 0
        self._intermediate_size = 0
        self._params_dtype: torch.dtype | None = None
        self._weight_loader = None
        self._global_experts = 0
        self._ep_size = 1
        self._ep_rank = 0
        self._local_expert_start = 0

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    def _check_parallel_and_shape(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        extra_weight_attrs: dict[str, Any],
    ) -> None:
        moe_tp_size = int(getattr(layer, "moe_tp_size", 1))
        moe_ep_size = int(getattr(layer, "moe_ep_size", 1))
        moe_ep_rank = int(getattr(layer, "moe_ep_rank", 0))
        global_num_experts = int(getattr(layer, "num_experts", num_experts))
        if moe_tp_size != 1:
            raise ValueError(
                "SGLang INT3 requires moe_tp_size=1; use TP4 with EP4 for the experimental path"
            )
        if moe_ep_size <= 0 or global_num_experts % moe_ep_size:
            raise ValueError("SGLang INT3 experts must divide evenly across EP ranks")
        if not 0 <= moe_ep_rank < moe_ep_size:
            raise ValueError("SGLang INT3 EP rank is outside the EP group")
        if getattr(layer, "num_local_experts", num_experts) != num_experts:
            raise ValueError("SGLang INT3 local expert count does not match its weights")
        if num_experts != global_num_experts // moe_ep_size:
            raise ValueError("SGLang INT3 expects equal contiguous expert ownership")
        if getattr(layer, "num_fused_shared_experts", 0):
            raise ValueError("SGLang INT3 keeps dense shared experts outside the MoE layer")
        if getattr(layer, "with_bias", False):
            raise ValueError("SGLang INT3 does not support expert bias")
        if getattr(layer, "use_presharded_weights", False):
            raise ValueError("SGLang INT3 does not support pre-sharded expert weights")
        if getattr(layer, "hidden_size", hidden_size) != hidden_size:
            raise ValueError("SGLang INT3 does not support a padded hidden width")
        if extra_weight_attrs.get("moe_intermediate_size", intermediate_size) != intermediate_size:
            raise ValueError("SGLang INT3 requires the full expert width on each rank")
        if getattr(layer, "is_gated", True) is False:
            raise ValueError("SGLang INT3 requires a gated expert MLP")
        if getattr(layer, "intermediate_size_per_partition", intermediate_size) != intermediate_size:
            raise ValueError("SGLang INT3 does not support padded or sharded expert widths")

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        if params_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("SGLang INT3 requires FP16 or BF16 activations")
        self._check_parallel_and_shape(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            extra_weight_attrs,
        )
        h = hidden_size
        i = intermediate_size_per_partition
        packed_columns(h)
        packed_columns(i)
        if num_experts <= 0:
            raise ValueError("SGLang INT3 expert count must be positive")

        self._local_experts = num_experts
        self._global_experts = int(getattr(layer, "num_experts", num_experts))
        self._ep_size = int(getattr(layer, "moe_ep_size", 1))
        self._ep_rank = int(getattr(layer, "moe_ep_rank", 0))
        self._local_expert_start = self._ep_rank * self._local_experts
        self._hidden_size = h
        self._intermediate_size = i
        self._params_dtype = params_dtype
        # The pre-KV workspace hook finds INT3 layers through this reference.
        layer._sglang_int3_scheme = self
        self._weight_loader = partial(self.weight_loader, layer=layer)
        self._weight_loader.supports_moe_loading = True

        attrs = {
            key: value
            for key, value in extra_weight_attrs.items()
            if key not in ("weight_loader", "with_bias")
        }
        attrs.update({"quant_method": "group", "is_transposed": False})
        shapes = {
            "w13_weight_packed": ((num_experts, 2 * i, packed_columns(h)), torch.int32),
            "w2_weight_packed": ((num_experts, h, packed_columns(i)), torch.int32),
            "w13_weight_scale": ((num_experts, 2 * i, h // GROUP_SIZE), torch.float16),
            "w2_weight_scale": ((num_experts, h, i // GROUP_SIZE), torch.float16),
            "w13_weight_shape": ((num_experts, 2), torch.int32),
            "w2_weight_shape": ((num_experts, 2), torch.int32),
        }
        for name, (shape, dtype) in shapes.items():
            parameter = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            set_weight_attrs(parameter, attrs)
            parameter.weight_loader = self._weight_loader
            parameter.int3_name = name
            layer.register_parameter(name, parameter)

        layer.num_groups_w13 = h // GROUP_SIZE
        layer.num_groups_w2 = i // GROUP_SIZE
        # The direct adapter does not use SGLang's packed INT4 runner.
        layer.a13_scale = None
        layer.a2_scale = None

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        *,
        layer: nn.Module,
    ) -> None:
        del weight_name
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"SGLang INT3 got invalid expert shard {shard_id!r}")
        if type(expert_id) is not int or not 0 <= expert_id < self._global_experts:
            raise ValueError("SGLang INT3 expects a valid global checkpoint expert ID")
        if getattr(param, "_sglang_require_global_experts", False):
            raise ValueError("SGLang INT3 does not support global expert storage")
        local_experts = _local_physical_experts(layer, expert_id)
        if not local_experts:
            # Each rank sees the same checkpoint stream. Drop non-owned experts
            # before validating or copying their tensors into rank-local storage.
            return
        name = getattr(param, "int3_name", None)
        if name not in {
            "w13_weight_packed",
            "w2_weight_packed",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_shape",
            "w2_weight_shape",
        }:
            raise ValueError("SGLang INT3 weight loader received an unknown parameter")

        down = shard_id == "w2"
        if name.startswith("w2_") != down:
            raise ValueError("SGLang INT3 checkpoint projection does not match its parameter")
        h, i = self._hidden_size, self._intermediate_size
        rows, columns = (h, i) if down else (i, h)
        kind = name.rsplit("_", 1)[-1]
        expected = {
            "packed": (rows, packed_columns(columns)),
            "scale": (rows, columns // GROUP_SIZE),
            "shape": (2,),
        }[kind]
        expected_dtype = torch.float16 if kind == "scale" else torch.int32
        if tuple(loaded_weight.shape) != expected or loaded_weight.dtype != expected_dtype:
            raise ValueError(
                f"SGLang INT3 {name} expects {expected} {expected_dtype}; "
                f"got {tuple(loaded_weight.shape)} {loaded_weight.dtype}"
            )
        if kind == "shape" and loaded_weight.tolist() != [rows, columns]:
            raise ValueError("SGLang INT3 weight_shape metadata does not match the model")

        for local_expert in local_experts:
            destination = param.data[local_expert]
            if not down and kind != "shape":
                destination = destination.narrow(0, 0 if shard_id == "w1" else i, i)

            if kind == "packed" and self.backend == "native":
                self._copy_native_packed(loaded_weight, destination)
                self._repacked.add((local_expert, shard_id))
            else:
                destination.copy_(loaded_weight)
            self._loaded.add((local_expert, shard_id, kind))

    @staticmethod
    def _copy_native_packed(loaded_weight: torch.Tensor, destination: torch.Tensor) -> None:
        from .native_int3 import native_int3

        if not loaded_weight.is_contiguous():
            raise ValueError("SGLang native INT3 requires contiguous checkpoint words")
        if destination.device.type == "cuda":
            scratch = torch.empty_like(
                loaded_weight,
                device=destination.device,
                memory_format=torch.contiguous_format,
            )
            scratch.copy_(loaded_weight, non_blocking=loaded_weight.is_pinned())
            native_int3.repack_out(scratch.unsqueeze(0), destination.unsqueeze(0))
            del scratch
        elif loaded_weight.device.type == "cpu":
            destination.copy_(native_int3.repack_dense(loaded_weight.unsqueeze(0)).squeeze(0))
        else:
            raise ValueError("SGLang native INT3 weights must be CPU or CUDA tensors")

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        expected = {
            (expert, projection, kind)
            for expert in range(self._local_experts)
            for projection in ("w1", "w2", "w3")
            for kind in ("packed", "scale", "shape")
        }
        missing = expected - self._loaded
        if missing:
            raise ValueError(f"SGLang INT3 checkpoint misses {len(missing)} expert tensors")
        if self.backend == "native":
            expected_repacked = {
                (expert, projection)
                for expert in range(self._local_experts)
                for projection in ("w1", "w2", "w3")
            }
            if self._repacked != expected_repacked:
                raise ValueError("SGLang native INT3 packed conversion is incomplete")

        for name in ("w13_weight_scale", "w2_weight_scale"):
            scales = getattr(layer, name)
            if not torch.all(torch.isfinite(scales) & (scales >= 0)):
                raise ValueError("SGLang INT3 scales must be finite and nonnegative")
        if self.backend == "native":
            # The native path follows WNA16's runtime scale precision. Checkpoint
            # scales are FP16, so BF16 serving must apply the same rounding as
            # the reference vLLM adapter before the first MoE call.
            if self._params_dtype is None:
                raise RuntimeError("SGLang INT3 activation dtype was not recorded")
            for name in ("w13_weight_scale", "w2_weight_scale"):
                parameter = getattr(layer, name)
                parameter.data = parameter.data.to(dtype=self._params_dtype)
        for name in ("w13_weight_packed", "w2_weight_packed"):
            if not getattr(layer, name).is_contiguous():
                raise ValueError("SGLang INT3 packed storage must be contiguous")

        w13 = layer.w13_weight_packed
        w2 = layer.w2_weight_packed
        w13_scale = layer.w13_weight_scale
        w2_scale = layer.w2_weight_scale
        packed_bytes = w13.numel() * w13.element_size() + w2.numel() * w2.element_size()
        scale_bytes = (
            w13_scale.numel() * w13_scale.element_size()
            + w2_scale.numel() * w2_scale.element_size()
        )
        shape_bytes = (
            layer.w13_weight_shape.numel() * layer.w13_weight_shape.element_size()
            + layer.w2_weight_shape.numel() * layer.w2_weight_shape.element_size()
        )
        self.storage_bytes = packed_bytes + scale_bytes + shape_bytes
        LOGGER.info(
            "SGLANG_INT3_ACTIVE SGINT3_ACTIVE layer=%s local_experts=%d "
            "global_experts=%d ep_rank=%d ep_size=%d "
            "packed_bits=3 group_size=128 w13=%s/%s/%dB w2=%s/%s/%dB "
            "w13_scale=%s/%s/%dB w2_scale=%s/%s/%dB metadata_bytes=%d "
            "storage_bytes=%d no_unpacked_expert_weights=True backend=%s",
            getattr(layer, "layer_name", "unknown"),
            self._local_experts,
            self._global_experts,
            self._ep_rank,
            self._ep_size,
            tuple(w13.shape),
            w13.dtype,
            w13.numel() * w13.element_size(),
            tuple(w2.shape),
            w2.dtype,
            w2.numel() * w2.element_size(),
            tuple(w13_scale.shape),
            w13_scale.dtype,
            w13_scale.numel() * w13_scale.element_size(),
            tuple(w2_scale.shape),
            w2_scale.dtype,
            w2_scale.numel() * w2_scale.element_size(),
            shape_bytes,
            self.storage_bytes,
            self.backend,
        )

    def create_moe_runner(
        self, layer: nn.Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        if (
            moe_runner_config.activation != "silu"
            or not moe_runner_config.is_gated
            or moe_runner_config.no_combine
            or moe_runner_config.gemm1_alpha is not None
            or moe_runner_config.gemm1_beta is not None
            or moe_runner_config.gemm1_clamp_limit is not None
            or moe_runner_config.swiglu_limit is not None
            or moe_runner_config.routed_scaling_factor not in (None, 1, 1.0)
        ):
            raise ValueError("SGLang INT3 supports standard gated SiLU MoE only")
        self.moe_runner_config = moe_runner_config
        # ``apply_weights`` runs the packed native kernel directly. SGLang's
        # normal MoE runner is intentionally not created for this scheme.

    def apply_weights(
        self,
        layer: nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if not dispatch_output.format.is_standard():
            raise ValueError("SGLang INT3 requires the standard MoE dispatcher")
        topk_output = dispatch_output.topk_output
        if not hasattr(topk_output, "topk_ids") or not hasattr(topk_output, "topk_weights"):
            raise ValueError("SGLang INT3 requires explicit top-k IDs and weights")
        x = dispatch_output.hidden_states
        if dispatch_output.hidden_states_scale is not None:
            raise ValueError("SGLang INT3 does not support quantized dispatch activations")
        if x.ndim != 2 or x.shape[1] != self._hidden_size:
            raise ValueError("SGLang INT3 received an unexpected hidden-state shape")
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("SGLang INT3 requires FP16 or BF16 activations")

        if self.backend == "native":
            from .native_int3.native_int3 import int3_moe as native_int3_moe
            from .workspace import chunked_native_moe
            from functools import partial
            int3_moe = partial(chunked_native_moe, native_int3_moe)
        else:
            from .int3_kernels import int3_moe

        expert_map = None
        global_num_experts = self._local_experts
        if self._ep_size > 1 and getattr(
            getattr(layer, "dispatcher", None), "local_expert_mapping", None
        ) is None:
            # Some fused dispatch backends keep global route IDs. Map those IDs
            # to this rank's packed expert slots. Standard dispatch already
            # applies the same mapping and uses -1 for remote experts.
            expert_map = expert_map_for_rank(
                self._global_experts,
                self._ep_size,
                self._ep_rank,
                device=topk_output.topk_ids.device,
            )
            global_num_experts = self._global_experts

        from .workspace import persistent_workspace_for_device

        workspace = persistent_workspace_for_device(x.device)
        output = int3_moe(
            x,
            layer.w13_weight_packed,
            layer.w2_weight_packed,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_output.topk_weights,
            topk_output.topk_ids,
            expert_map=expert_map,
            apply_router_weight_on_input=self.moe_runner_config.apply_router_weight_on_input,
            workspace=workspace,
            inplace=self.moe_runner_config.inplace,
            activation=self.moe_runner_config.activation,
            global_num_experts=global_num_experts,
        )
        return StandardCombineInput(hidden_states=output)


__all__ = [
    "SGLangINT3MoEScheme",
    "expert_map_for_rank",
    "local_expert_id",
    "_local_physical_experts",
    "packed_columns",
]
