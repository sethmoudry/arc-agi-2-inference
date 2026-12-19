"""Direct dense INT3 routed MoE kernels for the pinned runtime.

Weights stay in the Output B layout: int32 [E,N,3*K/32], FP16 scales
[E,N,K/128], and weight=(unsigned_code-4)*scale. No weight-sized unpacked
CUDA tensor is created. CPU helpers are references, never a CUDA fallback.
"""
from __future__ import annotations

from typing import MutableMapping

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU packing and reference tests do not need Triton.
    triton = None
    tl = None

GROUP_SIZE = 128
DECODE_MAX_M = 32


def resolve_tuning(m, k, *, topk=10, backend="auto", split_k=None, tuning=None):
    """Resolve shape-only launch choices. This helper also runs on the CPU.

    Explicit tuning never changes the weight layout. ``block_m`` applies only
    to the grouped dot path. Both backends support split-K reduction. Values
    deliberately use a finite set so invalid GPU requests fail before launch.
    """
    allowed = {"backend", "split_k", "block_m", "block_n", "block_k",
               "num_warps", "num_stages", "packed_load", "dot_store",
               "bf16_lookup", "index_bits"}
    if tuning is not None and (not isinstance(tuning, dict) or set(tuning) - allowed):
        raise ValueError("tuning must be a dictionary of supported launch parameters")
    selected = dict(tuning or {})
    backend = selected.pop("backend", backend)
    backend = ("gemv" if m <= DECODE_MAX_M else "grouped") if backend == "auto" else backend
    if backend not in ("gemv", "grouped", "routed_dot"):
        raise ValueError("backend must be auto, gemv, grouped, or routed_dot")
    split = selected.pop("split_k", split_k)
    if split is None:
        routes = m * topk
        split = ((4 if routes <= 20 and k >= 1024 else 2 if routes <= 80 and k >= 1024 else 1)
                 if backend == "gemv" else 1)
    result = dict(backend=backend, split_k=split, block_m=16,
                  block_n=16 if backend == "gemv" else 64,
                  block_k=128 if backend == "gemv" else 64,
                  num_warps=4, num_stages=3, packed_load="direct", dot_store="reduce",
                  bf16_lookup=False, index_bits=64)
    result.update(selected)
    limits = {"split_k": range(1, 33), "block_m": (16, 32),
              "block_n": (8, 16, 32, 64, 128), "block_k": (32, 64, 128, 256),
              "num_warps": (4, 8), "num_stages": (1, 2, 3, 4)}
    for key, values in limits.items():
        if type(result[key]) is not int or result[key] not in values:
            raise ValueError(f"unsupported INT3 tuning value: {key}={result[key]!r}")
    if backend != "gemv" and result["block_n"] < 16:
        raise ValueError("INT3 dot kernels require block_n at least 16")
    if result["packed_load"] not in ("direct", "broadcast", "gather"):
        raise ValueError("packed_load must be direct, broadcast, or gather")
    if result["dot_store"] not in ("reduce", "masked"):
        raise ValueError("dot_store must be reduce or masked")
    if backend != "routed_dot" and result["dot_store"] != "reduce":
        raise ValueError("dot_store=masked applies only to routed_dot")
    if type(result["bf16_lookup"]) is not bool:
        raise ValueError("bf16_lookup must be a boolean")
    if result["bf16_lookup"] and result["packed_load"] == "direct":
        raise ValueError("bf16_lookup requires broadcast or gather packed_load")
    if type(result["index_bits"]) is not int or result["index_bits"] not in (32, 64):
        raise ValueError("index_bits must be 32 or 64")
    return result


def padded_route_capacity(routes, experts, block_m=16):
    """Bound padded routes using the maximum number of occupied experts."""
    if any(type(value) is not int or value < 0 for value in (routes, experts)):
        raise ValueError("route and expert counts must be nonnegative integers")
    if block_m not in (16, 32):
        raise ValueError("grouped block_m must be 16 or 32")
    unrounded = routes + min(experts, routes) * (block_m - 1)
    return ((unrounded + block_m - 1) // block_m) * block_m


def projection_index_bits(requested, x_shape, packed_shape, scale_shape,
                          routes, split, block_n, block_k):
    """Use 32-bit element offsets only when every padded address also fits."""
    if requested == 64:
        return 64
    if requested != 32:
        raise ValueError("index_bits must be 32 or 64")
    e, n, width = packed_shape
    groups = scale_shape[-1]
    # Masked output rows and K tiles can form pointers beyond logical storage.
    # Include their maximum overrun before selecting narrow element arithmetic.
    k_overrun = block_k * split
    bounds = (x_shape[0] * x_shape[1] + k_overrun,
              e * n * width + block_n * width + k_overrun * 3 // 32,
              e * n * groups + block_n * groups + max(1, (k_overrun + 127) // 128),
              split * routes * n + block_n)
    return 32 if max(bounds) < 2**31 else 64


def reference_bf16_lookup(codes, scales):
    """CPU proof helper for the exact BF16 scale lookup used by the kernel."""
    if codes.device.type != "cpu" or scales.device.type != "cpu" or scales.dtype != torch.float16:
        raise ValueError("BF16 lookup proof requires CPU codes and FP16 scales")
    if codes.is_floating_point() or bool(((codes < 0) | (codes > 7)).any()):
        raise ValueError("BF16 lookup codes must be integers in [0,7]")
    base = scales.float().to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xffff
    triple = (scales.float() * 3.0).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xffff
    magnitude = (codes.to(torch.int32) - 4).abs()
    bits = torch.where(magnitude == 3, triple, base + ((magnitude >> 1) << 7))
    bits = torch.where((magnitude == 0) | ((base & 0x7fff) == 0), base & 0x8000, bits)
    bits ^= torch.where(codes < 4, 0x8000, 0)
    return bits.to(torch.int16).view(torch.bfloat16)


def compiled_kernel_diagnostics(compiled, *, include_ptx=False):
    """Read compile metadata only during an explicit, untimed diagnostic call.

    PTX is the compiled GPU instruction source. The optional snapshot remains
    in memory; the caller can save it after the probe. This helper writes no
    files and performs no GPU synchronization.
    """
    metadata = getattr(compiled, "metadata", None)
    result = {"n_regs": getattr(compiled, "n_regs", None),
              "n_spills": getattr(compiled, "n_spills", None),
              "shared_bytes": getattr(metadata, "shared", None)}
    for key in ("num_warps", "num_stages"):
        value = getattr(metadata, key, None)
        if value is not None:
            result[key] = value
    if include_ptx:
        assembly = getattr(compiled, "asm", {})
        result["ptx"] = assembly.get("ptx")
    return result


def _validate_diagnostics(x, diagnostics):
    if diagnostics is not None:
        if not isinstance(diagnostics, dict):
            raise ValueError("diagnostics must be a dictionary")
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            raise ValueError("INT3 diagnostics must run outside CUDA graph capture")


def _record_compiled(diagnostics, name, compiled, config, grid):
    if diagnostics is not None:
        record = compiled_kernel_diagnostics(compiled, include_ptx=bool(diagnostics.get("include_ptx", False)))
        record["tuning"] = dict(config)
        record["grid"] = list(grid)
        diagnostics.setdefault("kernels", {})[name] = record


def pack_int3(codes: torch.Tensor) -> torch.Tensor:
    """Pack CPU uint3 codes [...,K], K divisible by 32, without padding."""
    if codes.device.type != "cpu" or codes.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("pack_int3 requires a CPU integer tensor")
    if not codes.ndim or codes.shape[-1] % 32 or codes.shape[-1] == 0:
        raise ValueError("K must be positive and divisible by 32")
    if bool(((codes < 0) | (codes > 7)).any()):
        raise ValueError("codes must be in [0,7]")
    groups = codes.to(torch.int64).reshape(*codes.shape[:-1], -1, 32)
    words = torch.zeros((*groups.shape[:-1], 3), dtype=torch.int64)
    for i in range(32):
        word, shift = divmod(3 * i, 32)
        words[..., word] |= (groups[..., i] << shift) & 0xFFFFFFFF
        if shift > 29:
            words[..., word + 1] |= groups[..., i] >> (32 - shift)
    return words.reshape(*codes.shape[:-1], -1).to(torch.int32)


def unpack_int3(packed: torch.Tensor, k: int | None = None) -> torch.Tensor:
    """Unpack CPU dense words with logical shifts, including codes 10 and 21."""
    if packed.device.type != "cpu" or packed.dtype != torch.int32 or not packed.ndim:
        raise ValueError("unpack_int3 requires CPU int32 words")
    if packed.shape[-1] % 3:
        raise ValueError("packed width must be divisible by three")
    width = packed.shape[-1] * 32 // 3
    if k is not None and k != width:
        raise ValueError("K does not match the packed width")
    bits = torch.arange(width, dtype=torch.int64) * 3
    word, shift = bits // 32, bits % 32
    unsigned = packed.to(torch.int64) & 0xFFFFFFFF
    low = unsigned[..., word] >> shift
    # Clamp the second index; its mask is zero except at crossing elements.
    high = unsigned[..., (word + 1).clamp_max(packed.shape[-1] - 1)]
    high = (high << (32 - shift)) * (shift > 29)
    return ((low | high) & 7).to(torch.uint8)


def dequant_int3(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Return exact FP32 Output B weights on CPU."""
    codes = unpack_int3(packed)
    if scales.device.type != "cpu" or scales.dtype != torch.float16:
        raise ValueError("scales must be CPU FP16")
    expected = (*codes.shape[:-1], codes.shape[-1] // GROUP_SIZE)
    if codes.shape[-1] % GROUP_SIZE or tuple(scales.shape) != expected:
        raise ValueError("scales must cover groups of 128 columns")
    return (codes.float() - 4) * scales.float().repeat_interleave(GROUP_SIZE, -1)


def reference_routed_int3_gemm(x, packed, scales, topk_ids, *, expert_map=None,
                                input_is_routed=False, route_weights=None):
    """Independent CPU FP32 matmul with CUDA activation/weight cast semantics."""
    if x.device.type != "cpu" or topk_ids.device.type != "cpu":
        raise ValueError("the reference runs only on CPU")
    m, topk = topk_ids.shape
    weights = dequant_int3(packed, scales).to(x.dtype).float()
    out = torch.zeros((m * topk, packed.shape[1]), dtype=x.dtype)
    for route, global_id in enumerate(topk_ids.reshape(-1).tolist()):
        expert = global_id
        if expert_map is not None:
            expert = int(expert_map[global_id]) if 0 <= global_id < expert_map.numel() else -1
        if 0 <= expert < packed.shape[0]:
            row = route if input_is_routed else route // topk
            result = x[row].float() @ weights[expert].T
            if route_weights is not None:
                result = result * route_weights.reshape(-1)[route].float()
            out[route] = result.to(x.dtype)
    return out


def reference_int3_moe(x, w13_packed, w2_packed, w13_scale, w2_scale,
                       topk_weights, topk_ids, *, expert_map=None,
                       apply_router_weight_on_input=False, **kwargs):
    """CPU reference for gate/up, SiLU, down, and route reduction."""
    first_weights = topk_weights if apply_router_weight_on_input else None
    gate_up = reference_routed_int3_gemm(x, w13_packed, w13_scale, topk_ids,
        expert_map=expert_map, route_weights=first_weights)
    gate, up = gate_up.float().chunk(2, -1)
    activated = (F.silu(gate) * up).to(x.dtype)
    down = reference_routed_int3_gemm(activated, w2_packed, w2_scale, topk_ids,
        expert_map=expert_map, input_is_routed=True,
        route_weights=None if apply_router_weight_on_input else topk_weights)
    return down.float().reshape(x.shape[0], topk_ids.shape[1], -1).sum(1).to(x.dtype)


if triton is not None:
    @triton.jit
    def _load_int3(B, S, expert, n, k, N: tl.constexpr, K: tl.constexpr,
                   INDEX_BITS: tl.constexpr):
        """Register-only [Ntile,Ktile] unpack. Logical uint32 shifts are required."""
        bit = k * 3
        word, shift = bit // 32, bit % 32
        valid = (n[:, None] < N) & (k[None, :] < K) & (expert >= 0)
        index_type: tl.constexpr = tl.int32 if INDEX_BITS == 32 else tl.int64
        base = expert.to(index_type) * (N * (K * 3 // 32)) + n[:, None].to(index_type) * (K * 3 // 32)
        low = tl.load(B + base + word[None, :], valid, 0).to(tl.uint32)
        # Only crossing codes read the next word. Never read beyond the row.
        high = tl.load(B + base + word[None, :] + 1,
            valid & (shift[None, :] > 29), 0).to(tl.uint32)
        u = ((low >> shift[None, :]) | (high << (32 - shift[None, :]))) & 7
        scale = tl.load(S + expert.to(index_type) * (N * (K // 128))
            + n[:, None].to(index_type) * (K // 128) + k[None, :] // 128,
            valid, 0).to(tl.float32)
        return (u.to(tl.float32) - 4.0) * scale

    @triton.jit
    def _bf16_weight_lookup(u, scale):
        # The only odd magnitude is3. All other nonzero magnitudes are powers
        # of two, so their BF16 rounding equals a BF16 exponent increment.
        base = scale.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
        triple = (scale * 3.0).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
        magnitude = tl.abs(u.to(tl.int32) - 4)
        bits = tl.where(magnitude == 3, triple, base + ((magnitude >> 1) << 7))
        bits = tl.where((magnitude == 0) | ((base & 0x7fff) == 0), base & 0x8000, bits)
        bits = bits ^ tl.where(u < 4, 0x8000, 0)
        return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _load_int3_word_once(B, S, expert, n, start,
                             N: tl.constexpr, K: tl.constexpr,
                             BN: tl.constexpr, BK: tl.constexpr,
                             MODE: tl.constexpr, BF16_LOOKUP: tl.constexpr,
                             INDEX_BITS: tl.constexpr):
        """Load each packed word and scale once, then unpack in registers."""
        index_type: tl.constexpr = tl.int32 if INDEX_BITS == 32 else tl.int64
        base = expert.to(index_type) * (N * (K * 3 // 32)) + n.to(index_type) * (K * 3 // 32)
        if MODE == "broadcast":
            group = start // 32 + tl.arange(0, BK // 32)
            pointer = B + base[:, None] + group[None, :] * 3
            valid = (n[:, None] < N) & (group[None, :] * 32 < K) & (expert >= 0)
            word0 = tl.load(pointer, valid, 0).to(tl.uint32)
            word1 = tl.load(pointer + 1, valid, 0).to(tl.uint32)
            word2 = tl.load(pointer + 2, valid, 0).to(tl.uint32)
            code = tl.arange(0, 32)
            low = tl.where(code[None, None, :] <= 10, word0[:, :, None],
                           tl.where(code[None, None, :] <= 21, word1[:, :, None], word2[:, :, None]))
            high = tl.where(code[None, None, :] == 10, word1[:, :, None],
                            tl.where(code[None, None, :] == 21, word2[:, :, None], 0))
            shift = (3 * code) % 32
            u = (((low >> shift[None, None, :])
                  | (high << (32 - shift[None, None, :]))) & 7).reshape((BN, BK))
        else:
            WORDS: tl.constexpr = BK * 3 // 32
            WORD_TILE: tl.constexpr = triton.next_power_of_2(WORDS)
            word = tl.arange(0, WORD_TILE)
            valid = ((n[:, None] < N) & (word[None, :] < WORDS)
                     & (start * 3 // 32 + word[None, :] < K * 3 // 32) & (expert >= 0))
            words = tl.load(B + base[:, None] + start * 3 // 32 + word[None, :], valid, 0).to(tl.uint32)
            code = tl.arange(0, BK)
            index = (3 * code) // 32
            shift = (3 * code) % 32
            low = tl.gather(words, tl.broadcast_to(index[None, :], (BN, BK)), 1)
            high = tl.gather(words, tl.broadcast_to(tl.minimum(index + 1, WORD_TILE - 1)[None, :], (BN, BK)), 1)
            u = ((low >> shift[None, :])
                 | tl.where(shift[None, :] > 29, high << (32 - shift[None, :]), 0)) & 7
        scale_base = S + expert.to(index_type) * (N * (K // 128)) + n.to(index_type) * (K // 128)
        if BK <= 128:
            # BK is a power of two that divides 128. Its start is aligned to BK,
            # so the entire K tile uses one scale for each output row.
            scale = tl.load(scale_base + start // 128,
                            (n < N) & (start < K) & (expert >= 0), 0).to(tl.float32)
            if BF16_LOOKUP:
                return _bf16_weight_lookup(u, scale[:, None])
            else:
                return (u.to(tl.float32) - 4.0) * scale[:, None]
        else:
            group = start // 128 + tl.arange(0, BK // 128)
            scale = tl.load(scale_base[:, None] + group[None, :],
                            (n[:, None] < N) & (group[None, :] < K // 128) & (expert >= 0), 0).to(tl.float32)
            if BF16_LOOKUP:
                return _bf16_weight_lookup(u.reshape((BN, BK // 128, 128)), scale[:, :, None]).reshape((BN, BK))
            else:
                value = u.to(tl.float32) - 4.0
                return (value.reshape((BN, BK // 128, 128)) * scale[:, :, None]).reshape((BN, BK))

    @triton.jit
    def _weight_tile(B, S, expert, n, start, N: tl.constexpr, K: tl.constexpr,
                     BN: tl.constexpr, BK: tl.constexpr, MODE: tl.constexpr,
                     BF16_LOOKUP: tl.constexpr, INDEX_BITS: tl.constexpr):
        if MODE == "direct":
            return _load_int3(B, S, expert, n, start + tl.arange(0, BK), N, K, INDEX_BITS)
        else:
            return _load_int3_word_once(B, S, expert, n, start, N, K, BN, BK, MODE, BF16_LOOKUP, INDEX_BITS)

    @triton.jit
    def _gemv_partials(X, B, S, IDs, Map, P, N: tl.constexpr, K: tl.constexpr,
                       E: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
                       TOPK: tl.constexpr, HAS_MAP: tl.constexpr,
                       ROUTED: tl.constexpr, SPLIT: tl.constexpr,
                       BN: tl.constexpr, BK: tl.constexpr, PACKED_LOAD: tl.constexpr,
                       BF16_LOOKUP: tl.constexpr, INDEX_BITS: tl.constexpr):
        route, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        index_type: tl.constexpr = tl.int32 if INDEX_BITS == 32 else tl.int64
        expert = tl.load(IDs + route).to(tl.int32)
        if HAS_MAP:
            expert = tl.load(Map + expert, (expert >= 0) & (expert < G), -1).to(tl.int32)
        expert = tl.where((expert >= 0) & (expert < E), expert, -1)
        n = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        steps: tl.constexpr = triton.cdiv(K, BK * SPLIT)
        acc = tl.zeros((BN,), tl.float32)
        if expert >= 0:
            for step in range(steps):
                start = (ps * steps + step) * BK
                k = start + rk
                row = route if ROUTED else route // TOPK
                a = tl.load(X + row.to(index_type) * K + k, k < K, 0).to(tl.float32)
                # Match WNA16: cast dequantized weights to the activation type.
                b = _weight_tile(B, S, expert, n, start, N, K, BN, BK, PACKED_LOAD,
                                 BF16_LOOKUP and X.dtype.element_ty == tl.bfloat16, INDEX_BITS).to(X.dtype.element_ty).to(tl.float32)
                acc += tl.sum(b * a[None, :], 1)
        tl.store(P + (ps * R + route).to(index_type) * N + n, acc, n < N)

    @triton.jit
    def _routed_dot_partials(X, B, S, IDs, Map, P,
                             N: tl.constexpr, K: tl.constexpr,
                             E: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
                             TOPK: tl.constexpr, HAS_MAP: tl.constexpr,
                             ROUTED: tl.constexpr, SPLIT: tl.constexpr,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                             PACKED_LOAD: tl.constexpr, DOT_STORE: tl.constexpr,
                             BF16_LOOKUP: tl.constexpr, INDEX_BITS: tl.constexpr):
        """Use tensor cores for one route without route sorting or padding."""
        route, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        index_type: tl.constexpr = tl.int32 if INDEX_BITS == 32 else tl.int64
        expert = tl.load(IDs + route).to(tl.int32)
        if HAS_MAP:
            expert = tl.load(Map + expert, (expert >= 0) & (expert < G), -1).to(tl.int32)
        expert = tl.where((expert >= 0) & (expert < E), expert, -1)
        n = pn * BN + tl.arange(0, BN)
        rows = tl.arange(0, BM)
        rk = tl.arange(0, BK)
        steps: tl.constexpr = triton.cdiv(K, BK * SPLIT)
        acc = tl.zeros((BM, BN), tl.float32)
        if expert >= 0:
            for step in range(steps):
                start = (ps * steps + step) * BK
                k = start + rk
                row = route if ROUTED else route // TOPK
                a = tl.load(X + row.to(index_type) * K + k[None, :] + tl.zeros((BM, 1), tl.int32),
                            (rows[:, None] == 0) & (k[None, :] < K), 0)
                b = _weight_tile(B, S, expert, n, start, N, K, BN, BK, PACKED_LOAD,
                                 BF16_LOOKUP and X.dtype.element_ty == tl.bfloat16, INDEX_BITS).to(X.dtype.element_ty)
                acc = tl.dot(a, tl.trans(b), acc)
        if DOT_STORE == "masked":
            # Keep the tensor-core matrix layout. Only row zero has a real
            # input; discard the other rows without a cross-warp reduction.
            pointer = P + (ps * R + route).to(index_type) * N + n[None, :] + tl.zeros((BM, 1), tl.int32)
            tl.store(pointer, acc, (rows[:, None] == 0) & (n[None, :] < N))
        else:
            result = tl.sum(tl.where(rows[:, None] == 0, acc, 0.0), 0)
            tl.store(P + (ps * R + route).to(index_type) * N + n, result, n < N)

    @triton.jit
    def _count_routes(IDs, Map, Counts, R: tl.constexpr, E: tl.constexpr,
                      G: tl.constexpr, HAS_MAP: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        e = tl.load(IDs + r, r < R, -1).to(tl.int32)
        if HAS_MAP:
            e = tl.load(Map + e, (r < R) & (e >= 0) & (e < G), -1).to(tl.int32)
        tl.atomic_add(Counts + e, 1, (r < R) & (e >= 0) & (e < E), sem="relaxed")

    @triton.jit
    def _prefix_routes(Counts, Starts, Total, E: tl.constexpr, BM: tl.constexpr,
                       BLOCK: tl.constexpr):
        e = tl.arange(0, BLOCK)
        count = tl.load(Counts + e, e < E, 0)
        padded = tl.cdiv(count, BM) * BM
        end = tl.cumsum(padded)
        tl.store(Starts + e, end - padded, e < E)
        tl.store(Total, tl.sum(padded, 0))

    @triton.jit
    def _scatter_routes(IDs, Map, Starts, Cursors, Sorted, Experts,
                        R: tl.constexpr, E: tl.constexpr, G: tl.constexpr,
                        HAS_MAP: tl.constexpr, BM: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        e = tl.load(IDs + r, r < R, -1).to(tl.int32)
        if HAS_MAP:
            e = tl.load(Map + e, (r < R) & (e >= 0) & (e < G), -1).to(tl.int32)
        valid = (r < R) & (e >= 0) & (e < E)
        start = tl.load(Starts + e, valid, 0)
        rank = tl.atomic_add(Cursors + e, 1, valid, sem="relaxed")
        slot = start + rank
        tl.store(Sorted + slot, r, valid)
        tl.store(Experts + slot // BM, e, valid & (rank % BM == 0))

    @triton.jit
    def _grouped_partials(X, B, S, Sorted, Experts, Total, P,
                          N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                          TOPK: tl.constexpr, ROUTED: tl.constexpr,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          SPLIT: tl.constexpr, PACKED_LOAD: tl.constexpr,
                          BF16_LOOKUP: tl.constexpr, INDEX_BITS: tl.constexpr):
        pm, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        index_type: tl.constexpr = tl.int32 if INDEX_BITS == 32 else tl.int64
        if pm * BM >= tl.load(Total):
            return
        expert = tl.load(Experts + pm).to(tl.int32)
        r = tl.load(Sorted + pm * BM + tl.arange(0, BM))
        n = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        row = r if ROUTED else r // TOPK
        acc = tl.zeros((BM, BN), tl.float32)
        steps: tl.constexpr = triton.cdiv(K, BK * SPLIT)
        for step in range(steps):
            start = (ps * steps + step) * BK
            k = start + rk
            a = tl.load(X + row[:, None].to(index_type) * K + k[None, :],
                (r[:, None] < R) & (k[None, :] < K), 0)
            b = _weight_tile(B, S, expert, n, start, N, K, BN, BK, PACKED_LOAD,
                             BF16_LOOKUP and X.dtype.element_ty == tl.bfloat16, INDEX_BITS).to(X.dtype.element_ty)
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(P + (ps * R + r[:, None]).to(index_type) * N + n[None, :], acc,
                 (r[:, None] < R) & (n[None, :] < N))

    @triton.jit
    def _finish_gemm(P, W, Y, R: tl.constexpr, N: tl.constexpr,
                      SPLIT: tl.constexpr, WEIGHT: tl.constexpr, BLOCK: tl.constexpr):
        o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        a = tl.zeros((BLOCK,), tl.float32)
        for s in range(SPLIT):
            a += tl.load(P + s * R * N + o, o < R * N, 0)
        if WEIGHT:
            a *= tl.load(W + o // N, o < R * N, 0)
        tl.store(Y + o, a, o < R * N)

    @triton.jit
    def _gate_up(P, W, Y, R: tl.constexpr, I: tl.constexpr,
                 SPLIT: tl.constexpr, WEIGHT: tl.constexpr, BLOCK: tl.constexpr,
                 MARLIN_ROUNDING: tl.constexpr = False):
        o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        r, i = o // I, o % I
        gate = tl.zeros((BLOCK,), tl.float32)
        up = tl.zeros((BLOCK,), tl.float32)
        for s in range(SPLIT):
            gate += tl.load(P + (s * R + r).to(tl.int64) * (2 * I) + i, r < R, 0)
            up += tl.load(P + (s * R + r).to(tl.int64) * (2 * I) + I + i, r < R, 0)
        if MARLIN_ROUNDING:
            gate = gate.to(Y.dtype.element_ty).to(tl.float32)
            up = up.to(Y.dtype.element_ty).to(tl.float32)
        if WEIGHT:
            w = tl.load(W + r, r < R, 0)
            if MARLIN_ROUNDING:
                w = w.to(Y.dtype.element_ty).to(tl.float32)
            gate *= w
            up *= w
        gate = gate.to(Y.dtype.element_ty).to(tl.float32)
        up = up.to(Y.dtype.element_ty).to(tl.float32)
        activated = gate * tl.sigmoid(gate)
        if MARLIN_ROUNDING:
            # The pinned silu_and_mul rounds its SiLU result before the up
            # product, then rounds that product again when it stores output.
            activated = activated.to(Y.dtype.element_ty).to(tl.float32)
        value = activated * up
        tl.store(Y + o, value, o < R * I)

    @triton.jit
    def _reduce_routes(P, W, Y, M: tl.constexpr, N: tl.constexpr,
                       TOPK: tl.constexpr, SPLIT: tl.constexpr,
                       WEIGHT: tl.constexpr, BLOCK: tl.constexpr,
                       MARLIN_ROUNDING: tl.constexpr = False):
        o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m, n = o // N, o % N
        result = tl.zeros((BLOCK,), tl.float32)
        for j in range(TOPK):
            r = m * TOPK + j
            a = tl.zeros((BLOCK,), tl.float32)
            for s in range(SPLIT):
                a += tl.load(P + ((s * M * TOPK + r).to(tl.int64) * N + n), m < M, 0)
            if MARLIN_ROUNDING:
                a = a.to(Y.dtype.element_ty).to(tl.float32)
            if WEIGHT:
                w = tl.load(W + r, m < M, 0)
                if MARLIN_ROUNDING:
                    w = w.to(Y.dtype.element_ty).to(tl.float32)
                a *= w
            result += a.to(Y.dtype.element_ty).to(tl.float32)
        tl.store(Y + o, result, o < M * N)


def _buffer(workspace, name, shape, dtype, device, *, zero=False, fill=None):
    tensor = workspace.get(name) if workspace is not None else None
    if tensor is not None and tensor.dtype == dtype and tensor.device == device and all(
        have >= need for have, need in zip(tensor.shape, shape)
    ) and len(tensor.shape) == len(shape):
        if tuple(tensor.shape) != tuple(shape):
            if getattr(workspace, "strict_capacity", False):
                tensor = tensor[tuple(slice(0, n) for n in shape)]
            else:
                tensor = None
    else:
        tensor = None
    if tensor is None:
        if getattr(workspace, "strict_capacity", False):
            raise RuntimeError(
                f"INT3 persistent workspace capacity miss for {name}: requested {tuple(shape)}"
            )
        tensor = torch.empty(shape, dtype=dtype, device=device)
        if workspace is not None:
            workspace[name] = tensor
    if zero:
        tensor.zero_()
    if fill is not None:
        tensor.fill_(fill)
    return tensor


def _check(x, packed, scales, ids, expert_map, input_is_routed, route_weights):
    if x.ndim != 2 or packed.ndim != 3 or ids.ndim != 2 or scales.ndim != 3:
        raise ValueError("expected X[rows,K], B[E,N,3*K/32], S[E,N,K/128], IDs[M,topk]")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("CUDA activations must be FP16 or BF16")
    if packed.dtype != torch.int32 or scales.dtype != torch.float16:
        raise ValueError("packed weights must be INT32 and scales FP16")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("route IDs must be INT32 or INT64")
    e, n, width = packed.shape
    k = x.shape[1]
    if e <= 0 or n <= 0 or k <= 0 or k % 128 or width != k * 3 // 32:
        raise ValueError("invalid packed weight dimensions or group size")
    if tuple(scales.shape) != (e, n, k // 128):
        raise ValueError("invalid scale shape")
    m, topk = ids.shape
    if topk <= 0 or x.shape[0] != (m * topk if input_is_routed else m):
        raise ValueError("invalid activation rows or topk")
    tensors = [x, packed, scales, ids]
    if expert_map is not None:
        if expert_map.ndim != 1 or expert_map.dtype not in (torch.int32, torch.int64):
            raise ValueError("expert_map must be a one-dimensional integer tensor")
        tensors.append(expert_map)
    if route_weights is not None:
        if tuple(route_weights.shape) != tuple(ids.shape) or not route_weights.is_floating_point():
            raise ValueError("route weights must match route IDs")
        tensors.append(route_weights)
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("all kernel inputs must be contiguous")
    if not x.is_cuda or any(t.device != x.device for t in tensors):
        raise ValueError("all kernel inputs must use the same CUDA device")
    if triton is None:
        raise RuntimeError("Triton is required for the INT3 CUDA kernels")
    return m, topk, e, n, k


def _assignment(ids, expert_map, e, workspace, bm=16):
    """GPU-only route counting and padding; no host data read or synchronization."""
    r = ids.numel()
    # At most min(E,R) experts can have a route. Using E here launched hundreds
    # of empty row blocks for single-token decode with a 512-expert model.
    capacity = padded_route_capacity(r, e, bm)
    counts = _buffer(workspace, "route_counts", (e,), torch.int32, ids.device, zero=True)
    cursors = _buffer(workspace, "route_cursors", (e,), torch.int32, ids.device, zero=True)
    starts = _buffer(workspace, "route_starts", (e,), torch.int32, ids.device)
    sorted_ids = _buffer(workspace, "route_sorted", (capacity,), torch.int32, ids.device, fill=r)
    experts = _buffer(workspace, "route_experts", (capacity // bm,), torch.int32, ids.device)
    total = _buffer(workspace, "route_total", (1,), torch.int32, ids.device)
    map_arg = ids if expert_map is None else expert_map
    g = e if expert_map is None else expert_map.numel()
    _count_routes[(triton.cdiv(r, 256),)](ids, map_arg, counts, r, e, g, expert_map is not None, 256)
    _prefix_routes[(1,)](counts, starts, total, e, bm, triton.next_power_of_2(e))
    _scatter_routes[(triton.cdiv(r, 256),)](ids, map_arg, starts, cursors, sorted_ids, experts,
        r, e, g, expert_map is not None, bm, 256)
    return sorted_ids, experts, total, capacity, bm


def _partials(x, packed, scales, ids, expert_map, input_is_routed, backend,
              split_k, workspace, name, assignment=None, tuning=None, diagnostics=None):
    m, topk = ids.shape
    e, n, _ = packed.shape
    k, r = x.shape[1], ids.numel()
    config = resolve_tuning(m, k, topk=topk, backend=backend, split_k=split_k, tuning=tuning)
    backend, split = config["backend"], config["split_k"]
    bn, bk = config["block_n"], config["block_k"]
    requested_index_bits = config["index_bits"]
    config["index_bits"] = projection_index_bits(requested_index_bits, tuple(x.shape),
        tuple(packed.shape), tuple(scales.shape), r, split, bn, bk)
    if config["index_bits"] != requested_index_bits:
        config["requested_index_bits"] = requested_index_bits
    tail = (config["bf16_lookup"], config["index_bits"])
    launch = {"num_warps": config["num_warps"], "num_stages": config["num_stages"]}
    if backend in ("gemv", "routed_dot"):
        partial = _buffer(workspace, name, (split, r, n), torch.float32, x.device)
        common = (x, packed, scales, ids, ids if expert_map is None else expert_map,
                  partial, n, k, e, e if expert_map is None else expert_map.numel(),
                  r, topk, expert_map is not None, input_is_routed, split)
        grid = (r, triton.cdiv(n, bn), split)
        if backend == "gemv":
            compiled = _gemv_partials[grid](*common, bn, bk, config["packed_load"], *tail, **launch)
        else:
            compiled = _routed_dot_partials[grid](*common, config["block_m"], bn, bk,
                                                config["packed_load"], config["dot_store"], *tail, **launch)
    else:
        partial = _buffer(workspace, name, (split, r, n), torch.float32, x.device, zero=True)
        if assignment is None or assignment[-1] != config["block_m"]:
            assignment = _assignment(ids, expert_map, e, workspace, config["block_m"])
        sorted_ids, experts, total, capacity, bm = assignment
        grid = (capacity // bm, triton.cdiv(n, bn), split)
        compiled = _grouped_partials[grid](x, packed, scales,
            sorted_ids, experts, total, partial, n, k, r, topk, input_is_routed,
            bm, bn, bk, split, config["packed_load"], *tail, **launch)
    if diagnostics is not None:
        _record_compiled(diagnostics, name, compiled, config, grid)
    return partial, split, assignment


def routed_int3_gemm(x, packed, scales, topk_ids, *, expert_map=None,
                     input_is_routed=False, route_weights=None, backend="auto",
                     split_k=None, workspace: MutableMapping | None = None,
                     tuning=None, diagnostics=None):
    """Return [M*topk,N] in x.dtype. Route weights apply before the output cast.

    `input_is_routed=False` selects X[route//topk]; True selects X[route].
    expert_map maps global IDs to local IDs; -1 and invalid IDs produce zero.
    A workspace dictionary reuses buffers; its returned output aliases that
    dictionary and is overwritten by the next call with the same dictionary.
    All dispatch decisions use shapes. This function is CUDA graph safe.
    """
    _validate_diagnostics(x, diagnostics)
    m, topk, _, n, _ = _check(x, packed, scales, topk_ids, expert_map,
        input_is_routed, route_weights)
    out = _buffer(workspace, "gemm_output", (m * topk, n), x.dtype, x.device)
    if m == 0:
        return out
    partial, split, _ = _partials(x, packed, scales, topk_ids, expert_map,
        input_is_routed, backend, split_k, workspace, "gemm_partial", tuning=tuning,
        diagnostics=diagnostics)
    _finish_gemm[(triton.cdiv(out.numel(), 256),)](partial,
        topk_ids if route_weights is None else route_weights, out,
        m * topk, n, split, route_weights is not None, 256)
    return out


def int3_moe(x, w13_packed, w2_packed, w13_scale, w2_scale,
             topk_weights, topk_ids, *, expert_map=None,
             apply_router_weight_on_input=False, activation="silu",
             global_num_experts=-1, inplace=False, workspace: MutableMapping | None = None,
             backend="auto", split_k=None, tuning=None, w13_tuning=None, w2_tuning=None,
             diagnostics=None):
    """Direct packed gate/up -> SiLU multiply -> packed down -> route sum.

    w13=[localE,2*I,3*H/32], w2=[localE,H,3*I/32]; scales are FP16
    [localE,2*I,H/128] and [localE,H,I/128]. EP produces only local-expert
    contributions. The vLLM runner performs its normal cross-rank reduction.
    `apply_router_weight_on_input` follows vLLM: weight gate/up projection
    before activation. Otherwise weight each down result before its cast.
    Optional workspace owns reused buffers. No weight expansion is allocated.
    ``tuning`` changes launch parameters for both projections. ``w13_tuning``
    and ``w2_tuning`` override those parameters for each projection separately.
    An explicit ``diagnostics`` dictionary records compiled projection metadata.
    Use diagnostics only for an untimed probe outside CUDA graph capture.
    """
    _validate_diagnostics(x, diagnostics)
    activation = getattr(activation, "value", activation)
    if activation != "silu":
        raise ValueError("INT3 MoE supports only silu gate/up activation")
    m, topk, e, n, h = _check(x, w13_packed, w13_scale, topk_ids,
        expert_map, False, topk_weights)
    if n % 2 or n // 2 % 128 or tuple(w2_packed.shape) != (e, h, (n // 2) * 3 // 32):
        raise ValueError("gate/up and down shapes do not agree")
    if tuple(w2_scale.shape) != (e, h, (n // 2) // 128):
        raise ValueError("invalid down scale shape")
    if w2_packed.dtype != torch.int32 or w2_scale.dtype != torch.float16:
        raise ValueError("down weights must be INT32 and scales FP16")
    if any(t.device != x.device or not t.is_contiguous() for t in (w2_packed, w2_scale)):
        raise ValueError("down weights and scales must be contiguous on the activation device")
    expected_global = e if expert_map is None else expert_map.numel()
    if global_num_experts not in (-1, expected_global):
        raise ValueError("global_num_experts does not match the expert map")
    out = x if inplace else _buffer(workspace, "moe_output", (m, h), x.dtype, x.device)
    if m == 0:
        return out
    tune13 = dict(tuning or {})
    tune13.update(w13_tuning or {})
    tune2 = dict(tuning or {})
    tune2.update(w2_tuning or {})
    gate_up, split13, assignment = _partials(x, w13_packed, w13_scale, topk_ids,
        expert_map, False, backend, split_k, workspace, "w13_partial", tuning=tune13,
        diagnostics=diagnostics)
    intermediate = _buffer(workspace, "moe_activation", (m * topk, n // 2), x.dtype, x.device)
    _gate_up[(triton.cdiv(intermediate.numel(), 256),)](gate_up, topk_weights,
        intermediate, m * topk, n // 2, split13, apply_router_weight_on_input, 256)
    down, split2, _ = _partials(intermediate, w2_packed, w2_scale, topk_ids,
        expert_map, True, backend, split_k, workspace, "w2_partial", assignment, tuning=tune2,
        diagnostics=diagnostics)
    _reduce_routes[(triton.cdiv(out.numel(), 256),)](down, topk_weights, out,
        m, h, topk, split2, not apply_router_weight_on_input, 256)
    return out


__all__ = ["GROUP_SIZE", "DECODE_MAX_M", "pack_int3", "unpack_int3", "dequant_int3",
    "reference_routed_int3_gemm", "reference_int3_moe", "routed_int3_gemm", "int3_moe",
    "resolve_tuning", "padded_route_capacity", "compiled_kernel_diagnostics",
    "projection_index_bits", "reference_bf16_lookup"]
