#!/usr/bin/env python3
"""Report selected SGLang feature settings and real rank-zero counters."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any


_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([^\s]+)")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"')


def _option(options: dict[str, Any], key: str) -> str:
    value = options.get(key)
    return str(value) if value is not None else "unavailable"


def _server_value(server_info: dict[str, Any], key: str, option: str,
                  options: dict[str, Any]) -> str:
    value = server_info.get(key)
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return str(value)
    return _option(options, option)


def _gb(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.3f}"


def _log_text(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _probe_receipts(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    receipts = []
    for match in re.finditer(r"SGLANG_PRE_KV_MEASURED_RESERVE", text):
        payload_text = text[match.end():].splitlines()[0].strip()
        if payload_text.startswith((":", "=")):
            payload_text = payload_text[1:].lstrip()
        try:
            payload, _ = decoder.raw_decode(payload_text)
        except json.JSONDecodeError:
            try:
                payload = ast.literal_eval(payload_text)
            except (ValueError, SyntaxError):
                continue
        if isinstance(payload, dict):
            receipts.append(payload)
    return receipts


def _json_marker_rows(text: str, marker: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    rows = []
    for match in re.finditer(re.escape(marker), text):
        payload_text = text[match.end():].splitlines()[0].strip()
        if payload_text.startswith((":", "=")):
            payload_text = payload_text[1:].lstrip()
        try:
            payload, _ = decoder.raw_decode(payload_text)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _ranked_json_marker_rows(text: str, marker: str) -> dict[int, dict[str, Any]]:
    decoder = json.JSONDecoder()
    rows = {}
    for line in text.splitlines():
        if marker not in line:
            continue
        prefix, _, payload_text = line.partition(marker)
        rank_match = re.search(r"\bTP(?P<rank>\d+)\b", prefix)
        if rank_match is None:
            continue
        payload_text = payload_text.strip()
        if payload_text.startswith((":", "=")):
            payload_text = payload_text[1:].lstrip()
        try:
            payload, _ = decoder.raw_decode(payload_text)
        except json.JSONDecodeError:
            try:
                payload = ast.literal_eval(payload_text)
            except (ValueError, SyntaxError):
                continue
        if isinstance(payload, dict):
            rows[int(rank_match.group("rank"))] = payload
    return rows


_WEIGHT_LOAD = re.compile(
    r"TP(?P<rank>\d+).*?Load weight end\..*?type=(?P<kind>\S+).*?mem usage=(?P<gb>[0-9.]+) GB"
)
_MAMBA = re.compile(
    r"TP(?P<rank>\d+).*?Mamba Cache is allocated .*?conv_state size: (?P<conv>[0-9.]+)GB, "
    r"ssm_state size: (?P<ssm>[0-9.]+)GB intermediate_ssm_state_cache size: (?P<inter_ssm>[0-9.]+)GB "
    r"intermediate_conv_window_cache size: (?P<inter_conv>[0-9.]+)GB"
)
_KV_ALLOC = re.compile(
    r"TP(?P<rank>\d+).*?KV Cache is allocated\..*?#tokens: (?P<tokens>[0-9,]+), "
    r"K size: (?P<key>[0-9.]+) GB, V size: (?P<value>[0-9.]+) GB"
)


def native_weight_sizes(server_log: Path | None) -> tuple[dict[int, float], dict[int, float]]:
    text = _log_text(server_log)
    weights: dict[int, float] = {}
    drafts: dict[int, float] = {}
    for match in _WEIGHT_LOAD.finditer(text):
        rank = int(match.group("rank"))
        target = drafts if "MTP" in match.group("kind") else weights
        target[rank] = float(match.group("gb"))
    return weights, drafts


def native_draft_weight_gb(server_log: Path | None) -> float | None:
    _, drafts = native_weight_sizes(server_log)
    if set(drafts) != {0, 1, 2, 3}:
        return None
    return drafts[0]


def _memory_budget_values(server_log: Path | None) -> dict[str, Any] | None:
    """Read per-rank allocations from native load logs and memory snapshots."""
    text = _log_text(server_log)
    if not text:
        return None

    weights, drafts = native_weight_sizes(server_log)

    # Mamba logs include a temporary profiling pool before the final pool.
    # Keep the last native allocation per rank. The drafter shares this pool.
    mamba: dict[int, float] = {}
    for match in _MAMBA.finditer(text):
        mamba[int(match.group("rank"))] = sum(
            float(match.group(name))
            for name in ("conv", "ssm", "inter_ssm", "inter_conv")
        )

    probes = _probe_receipts(text)
    temporary_tokens = {
        row.get("temporary_kv_pool_tokens")
        for row in probes
        if type(row.get("temporary_kv_pool_tokens")) is int
    }
    if not temporary_tokens:
        return None
    kv_rows: dict[int, list[tuple[int, float, float]]] = {}
    for match in _KV_ALLOC.finditer(text):
        tokens = int(match.group("tokens").replace(",", ""))
        if tokens in temporary_tokens:
            continue
        value = (tokens, float(match.group("key")), float(match.group("value")))
        kv_rows.setdefault(int(match.group("rank")), []).append(value)
    kv = {rank: sum(key + value for _, key, value in pools)
          for rank, pools in kv_rows.items()}

    snapshots = _json_marker_rows(text, "SGLANG_MEMORY_SNAPSHOT")
    before: dict[int, dict[str, int]] = {}
    after: dict[int, dict[str, int]] = {}
    for row in snapshots:
        rank = row.get("rank")
        phase = row.get("phase")
        required = ("allocated_bytes", "reserved_bytes", "free_bytes", "total_bytes")
        if type(rank) is not int or any(type(row.get(key)) is not int for key in required):
            continue
        if phase == "before_graphs":
            before[rank] = row
        elif phase == "after_graphs":
            after[rank] = row

    reserve = None
    transient = None
    reserve_released = "SGLANG_KV_AUX_RESERVE_RELEASED" in text
    for row in probes:
        held_bytes = row.get("held_reserve_bytes")
        if type(held_bytes) is not int:
            held_bytes = row.get("distributed_max_required_reserve_bytes")
        transient_bytes = row.get("distributed_max_transient_peak_bytes")
        if type(transient_bytes) is not int:
            transient_bytes = row.get("transient_peak_bytes")
        if type(held_bytes) is int and held_bytes > 0:
            reserve = held_bytes / (1024 ** 3)
        elif type(transient_bytes) is int and transient_bytes > 0:
            reserve_mib = row.get("reserve_mib")
            if type(reserve_mib) is int and reserve_mib > 0:
                reserve = reserve_mib / 1024
        if type(transient_bytes) is int and transient_bytes > 0:
            transient = transient_bytes / (1024 ** 3)
    workspace_rows = _ranked_json_marker_rows(
        text, "SGLANG_INT3_PERSISTENT_WORKSPACE_PRE_KV"
    )
    workspace = {}
    for rank, row in workspace_rows.items():
        allocated = row.get("allocated_bytes")
        if type(allocated) is int and allocated >= 0:
            workspace[rank] = allocated / (1024 ** 3)
    ranks = set(weights) & set(drafts) & set(mamba) & set(kv) & set(before) & set(after)
    if not ranks:
        return None
    rows = {}
    for rank in ranks:
        prior, current = before[rank], after[rank]
        rows[rank] = {
            "weights_gb": weights[rank],
            "draft_gb": drafts[rank],
            "mamba_gb": mamba[rank],
            "kv_gb": kv[rank],
            "reserve_gb": reserve,
            "reserve_released": reserve_released,
            "measured_transient_gb": transient,
            "workspace_gb": workspace.get(rank),
            "graphs_gb": max(0, current["reserved_bytes"] - prior["reserved_bytes"]) / (1024 ** 3),
            "graphs_allocated_gb": max(0, current["allocated_bytes"] - prior["allocated_bytes"]) / (1024 ** 3),
            "free_after_graphs_gb": current["free_bytes"] / (1024 ** 3),
            "total_gb": current["total_bytes"] / (1024 ** 3),
        }
    return rows


def _memory_budget_line_for_rank(rows: dict[int, dict[str, Any]], rank: int,
                                free_ready_gb: float | None = None) -> str | None:
    value = rows[rank]
    known = ("weights_gb", "draft_gb", "mamba_gb", "kv_gb", "reserve_gb",
             "measured_transient_gb", "graphs_gb", "graphs_allocated_gb",
             "workspace_gb", "free_after_graphs_gb", "total_gb")
    if any(value[key] is None for key in known):
        return None
    known_sum = sum(value[key] for key in (
        "weights_gb", "draft_gb", "mamba_gb", "kv_gb", "graphs_gb"
    ))
    if not value["reserve_released"]:
        known_sum += value["reserve_gb"]
    if value["workspace_gb"] is not None:
        known_sum += value["workspace_gb"]
    used = value["total_gb"] - value["free_after_graphs_gb"]
    other = used - known_sum
    startup_late = (value["free_after_graphs_gb"] - free_ready_gb
                    if free_ready_gb is not None else None)
    other_text = _gb(other) if other >= 0 else "unavailable"
    return (
        "SGLANG_FEATURE memory_budget "
        f"weights_gb={_gb(value['weights_gb'])} "
        f"draft_gb={_gb(value['draft_gb'])} "
        f"mamba_gb={_gb(value['mamba_gb'])} "
        f"kv_gb={_gb(value['kv_gb'])} "
        f"reserve_gb={_gb(value['reserve_gb'])} "
        f"reserve_released={'true' if value['reserve_released'] else 'false'} "
        f"measured_transient_gb={_gb(value['measured_transient_gb'])} "
        f"graphs_gb={_gb(value['graphs_gb'])} "
        f"graphs_allocated_gb={_gb(value['graphs_allocated_gb'])} "
        f"workspace_gb={_gb(value['workspace_gb'])} "
        f"other_gb={other_text} "
        f"free_after_graphs_gb={_gb(value['free_after_graphs_gb'])} "
        f"free_ready_gb={_gb(free_ready_gb)} "
        f"startup_late_gb={_gb(startup_late)} unit=GiB rank={rank}"
    )


def _ready_free_gib(readiness_snapshot: Path | None) -> dict[int, float]:
    if readiness_snapshot is None:
        return {}
    try:
        snapshot = json.loads(Path(readiness_snapshot).read_text())
    except (OSError, ValueError, TypeError):
        return {}
    gpu_rows = snapshot.get("gpu") if isinstance(snapshot, dict) else None
    if not isinstance(gpu_rows, list):
        return {}
    values = {}
    for row in gpu_rows:
        if not isinstance(row, dict):
            continue
        rank, free_mib = row.get("index"), row.get("free_mib")
        if type(rank) is int and 0 <= rank < 4 and type(free_mib) is int and free_mib >= 0:
            values[rank] = free_mib / 1024
    return values


def memory_budget_lines(server_log: Path | None,
                        readiness_snapshot: Path | None = None) -> list[str]:
    rows = _memory_budget_values(server_log)
    if not rows:
        return []
    if set(rows) != {0, 1, 2, 3}:
        return []
    ready_free = _ready_free_gib(readiness_snapshot)
    lines = [_memory_budget_line_for_rank(rows, rank, ready_free.get(rank))
             for rank in range(4)]
    if any(line is None for line in lines):
        return []
    return lines


def memory_budget_line(server_log: Path | None) -> str | None:
    """Keep the original rank-zero API for existing callers."""
    lines = memory_budget_lines(server_log)
    return next((line for line in lines if line.endswith("rank=0")), None)


def startup_lines(plan: dict[str, Any], draft_path: str | Path,
                  server_info: dict[str, Any] | None = None,
                  admission_step: int | None = None,
                  server_log: Path | None = None,
                  readiness_snapshot: Path | None = None) -> list[str]:
    """Build startup lines from the actual server information and launch plan."""
    options = plan.get("options") or {}
    env = plan.get("environment") or {}
    server_info = server_info or {}
    compact = env.get("SGLANG_MAMBA_COMPACT_STATE") == "1"
    dcp = _server_value(server_info, "dcp_size", "--dcp-size", options)
    pair = env.get("SGLANG_QSA_DCP") == "1" and dcp == "2"
    shared = env.get("SGLANG_DRAFT_SHARED_DENSE") == "1"
    draft_gb = _gb(native_draft_weight_gb(server_log))
    lines = [
        "SGLANG_FEATURE compact_mamba "
        f"slots={_server_value(server_info, 'max_mamba_cache_size', '--max-mamba-cache-size', options) if compact else 'unavailable'} "
        f"running={_server_value(server_info, 'max_running_requests', '--max-running-requests', options) if compact else 'unavailable'} "
        f"states_per_request={'2' if compact else 'unavailable'} rank=0",
        "SGLANG_FEATURE pair_split "
        f"phase={'2' if pair else 'unavailable'} "
        f"dcp={dcp if pair else 'unavailable'} rank=0",
        "SGLANG_FEATURE drafter "
        f"shared_head_embed={'true' if shared else 'false'} "
        f"draft_gb={draft_gb} moe_chunk_tokens={env.get('SGLANG_MARLIN_MOE_CHUNK_TOKENS', 'unavailable')} rank=0",
    ]
    if env.get("SGLANG_LOCAL_METRICS") == "1":
        lines.append("SGLANG_FEATURE metrics local_shared_files=true "
                     f"directory={env.get('PROMETHEUS_MULTIPROC_DIR', 'unavailable')} rank=0")
    if env.get("SGLANG_HICACHE_DRAIN_ON_RESET") == "1":
        lines.append("SGLANG_FEATURE reset_drain device_fence=true storage_backend=disabled rank=0")
    graph_sizes = options.get("--cuda-graph-bs-decode")
    if graph_sizes is not None:
        sizes = ",".join(map(str, graph_sizes)) if isinstance(graph_sizes, list) else str(graph_sizes)
        lines.append("SGLANG_FEATURE cuda_graphs "
                     f"sizes={sizes} padding={'false' if '--disable-cuda-graph-padding' in options else 'true'} rank=0")
    if plan.get("image_memory_profile"):
        encoder_gb = measured_transient_peak_gb(server_log)
        probe = _measured_reserve_payload(server_log) if server_log else {}
        capture_mode = probe.get("profile_capture_hidden_mode", "unavailable")
        inplace_silu = "true" if env.get("SGLANG_QWEN4_PLE_INPLACE_SILU") == "1" else "false"
        raw_feature_defer = (
            "true"
            if env.get("SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE") == "1"
            else "false"
        )
        defer_marker = "SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE active=true"
        defer_fired = "true" if defer_marker in _log_text(server_log) else "false"
        encoder_max_items = env.get("SGLANG_MM_ENCODER_MAX_ITEMS", "0")
        options = plan.get("options") or {}
        image_limit = _json_option(options.get("--limit-mm-data-per-request"), "image")
        video_limit = _json_option(options.get("--limit-mm-data-per-request"), "video")
        preprocess_mb = options.get("--mm-preprocess-cache-size-mb", "unavailable")
        global_cache = "true" if "--enable-mm-global-cache" in options else "false"
        embedding_cache_mb = env.get("SGLANG_VLM_CACHE_SIZE_MB", "unavailable")
        lines.append(
            "SGLANG_FEATURE image_memory "
            "max_pixels=1048576 "
            f"images_per_request={image_limit} video_per_request={video_limit} "
            f"processor_cache_mb={preprocess_mb} embedding_cache_mb={embedding_cache_mb} "
            f"global_embedding_cache={global_cache} "
            "image_hash_reuse=content_hash "
            f"encoder_peak_gb={encoder_gb} encoder_peak_kind=upper_bound "
            f"profile_hidden_mode={capture_mode} ple_inplace_silu={inplace_silu} "
            f"qwen4_raw_feature_defer={raw_feature_defer} qwen4_raw_feature_defer_fired={defer_fired} "
            f"mm_encoder_max_items={encoder_max_items} "
            f"ple_inplace_residual={inplace_silu} ple_release_dead_buffers={inplace_silu} unit=GiB rank=0")
    lines.extend(memory_budget_lines(server_log, readiness_snapshot))
    if admission_step is not None:
        lines.append(f"SGLANG_FEATURE staggered_admission step={int(admission_step)} rank=0")
    return lines


def _json_option(value: Any, key: str) -> str:
    if not isinstance(value, str):
        return "unavailable"
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        return "unavailable"
    item = parsed.get(key) if isinstance(parsed, dict) else None
    return str(item) if type(item) is int and item >= 0 else "unavailable"


def measured_transient_peak_gb(server_log: Path | None) -> str:
    """Return actual distributed transient vision-profile peak in GiB."""
    if server_log is None:
        return "unavailable"
    payload = _measured_reserve_payload(server_log)
    value = payload.get("distributed_max_encoder_peak_bytes")
    if type(value) is not int or value <= 0:
        value = payload.get("encoder_peak_bytes")
    if type(value) is not int or value <= 0:
        return "unavailable"
    return f"{value / (1024 ** 3):.3f}"


def _measured_reserve_payload(server_log: Path) -> dict[str, Any]:
    try:
        text = server_log.read_text(errors="replace")
    except OSError:
        return {}
    marker = "SGLANG_PRE_KV_MEASURED_RESERVE"
    decoder = json.JSONDecoder()
    latest: dict[str, Any] = {}
    for match in re.finditer(re.escape(marker), text):
        payload_text = text[match.end():].splitlines()[0].strip()
        if payload_text.startswith((":", "=")):
            payload_text = payload_text[1:].lstrip()
        try:
            payload, _ = decoder.raw_decode(payload_text)
        except json.JSONDecodeError:
            try:
                payload = ast.literal_eval(payload_text)
            except (ValueError, SyntaxError):
                continue
        if isinstance(payload, dict):
            latest = payload
    return latest


def parse_rank_zero_metrics(body: str) -> dict[str, float | None]:
    """Read one unified TP-rank-zero value for each requested metric."""
    wanted = {
        "host_hits": ("sglang:prefill_effective_tokens_total", {"mode": "host_hit"}),
        "mamba_slots_used": ("sglang:mamba_used_tokens", {}),
        "kv_used_tokens": ("sglang:kv_used_tokens", {}),
        "accept_length": ("sglang:spec_accept_length", {}),
        "kv_available_tokens": ("sglang:kv_available_tokens", {}),
        "kv_evictable_tokens": ("sglang:kv_evictable_tokens", {}),
    }
    values: dict[str, list[float]] = {key: [] for key in wanted}
    capacity_labels: dict[str, list[tuple[tuple[str, str], ...]]] = {
        key: [] for key in ("kv_available_tokens", "kv_evictable_tokens", "kv_used_tokens")
    }
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if match is None:
            continue
        name, raw_labels, raw_value = match.groups()
        if name not in {item[0] for item in wanted.values()}:
            continue
        labels = dict(_LABEL.findall(raw_labels or ""))
        if labels.get("engine_type") != "unified" or labels.get("tp_rank") != "0":
            continue
        if labels.get("pp_rank", "0") != "0" or labels.get("moe_ep_rank", "0") != "0":
            continue
        try:
            value = float(raw_value)
        except ValueError:
            continue
        if not (value >= 0 and value < float("inf")):
            continue
        for key, (wanted_name, required) in wanted.items():
            if name == wanted_name and all(labels.get(k) == v for k, v in required.items()):
                values[key].append(value)
                if key in capacity_labels:
                    capacity_labels[key].append(tuple(sorted(labels.items())))
    result = {key: rows[0] if len(rows) == 1 else None for key, rows in values.items()}
    capacity_names = ("kv_available_tokens", "kv_evictable_tokens", "kv_used_tokens")
    capacity_values = [result[name] for name in capacity_names]
    # SGLang exposes these as scheduler gauges. Their sum is logical capacity,
    # including under DCP. Never infer it from physical server-info rows.
    labels_match = (all(len(capacity_labels[name]) == 1 for name in capacity_names)
                    and len({capacity_labels[name][0] for name in capacity_names}) == 1)
    result["kv_pool_tokens"] = (
        sum(capacity_values)
        if labels_match and all(value is not None and value.is_integer() for value in capacity_values)
        else None
    )
    return result


def _metrics(endpoint: str, timeout: float = 10) -> dict[str, float | None]:
    request = urllib.request.Request(endpoint.rstrip("/") + "/metrics")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return parse_rank_zero_metrics(response.read().decode("utf-8", errors="replace"))


def _fmt(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return str(int(value)) if value.is_integer() else f"{value:.4f}"


def _server_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def measured_peak_bytes(server_log: Path) -> int | None:
    """Read the distributed maximum from the measured pre-KV hook log."""
    try:
        text = server_log.read_text(errors="replace")
    except OSError:
        return None
    marker = "SGLANG_PRE_KV_MEASURED_RESERVE"
    decoder = json.JSONDecoder()
    for match in re.finditer(re.escape(marker), text):
        start = match.end()
        remainder = text[start:].splitlines()
        payload_text = remainder[0].strip() if remainder else ""
        if payload_text.startswith((':', '=')):
            payload_text = payload_text[1:].lstrip()
        try:
            payload, _ = decoder.raw_decode(payload_text)
        except json.JSONDecodeError:
            try:
                payload = ast.literal_eval(payload_text)
            except (ValueError, SyntaxError):
                continue
        value = payload.get("distributed_max_measured_peak_bytes") if isinstance(payload, dict) else None
        if type(value) is int and value > 0:
            return value
    return None


def kv_reserve_line(peak_bytes: int | None, pool_tokens: float | None,
                    free_after_graphs_gb: float | None) -> str | None:
    if (peak_bytes is None or pool_tokens is None or free_after_graphs_gb is None
            or peak_bytes <= 0 or pool_tokens < 0 or not pool_tokens.is_integer()
            or free_after_graphs_gb < 0):
        return None
    peak_gb = peak_bytes / (1024 ** 3)
    return ("SGLANG_FEATURE kv_reserve "
            f"measured_peak_gb={peak_gb:.3f} pool_tokens={int(pool_tokens)} "
            f"free_after_graphs_gb={free_after_graphs_gb:.3f} rank=0")


def monitor(endpoint: str, server_pid: int, output: Path,
            interval: float = 60.0, max_samples: int | None = None,
            server_log: Path | None = None, first_long_receipt: Path | None = None,
            free_after_graphs_gb: float | None = None,
            capacity_poll_interval: float = 5.0) -> None:
    """Write one line per interval. Missing measurements remain unavailable."""
    if interval <= 0:
        raise ValueError("interval must be positive")
    if capacity_poll_interval <= 0:
        raise ValueError("capacity poll interval must be positive")
    previous: dict[str, float | None] | None
    try:
        previous = _metrics(endpoint)
    except Exception:
        previous = None
    start = time.monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    samples = 0
    reserve_reported = False
    next_sample = start + interval
    with output.open("a", encoding="utf-8") as stream:
        while _server_alive(server_pid) and (max_samples is None or samples < max_samples):
            now = time.monotonic()
            waiting_for_reserve = (not reserve_reported and server_log is not None
                                   and first_long_receipt is not None)
            until_sample = max(0.0, next_sample - now)
            delay = until_sample
            if waiting_for_reserve:
                delay = min(delay, capacity_poll_interval)
            else:
                delay = max(delay, 0.0)
            sample_due = delay >= until_sample
            time.sleep(delay)
            if not _server_alive(server_pid):
                break
            try:
                current = _metrics(endpoint)
            except Exception:
                current = {"host_hits": None, "mamba_slots_used": None,
                           "kv_used_tokens": None, "accept_length": None}
            if (waiting_for_reserve and first_long_receipt.exists()):
                peak_bytes = measured_peak_bytes(server_log)
                line = kv_reserve_line(
                    peak_bytes, current.get("kv_pool_tokens"),
                    free_after_graphs_gb)
                if line is not None:
                    row = {"kind": "kv_reserve", "line": line,
                           "measured_peak_bytes": peak_bytes,
                           "pool_tokens": int(current["kv_pool_tokens"]),
                           "free_after_graphs_gb": free_after_graphs_gb,
                           "memory_unit": "GiB"}
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    print(line, flush=True)
                    reserve_reported = True
            if not sample_due:
                continue
            hits = None
            if (previous is not None and previous.get("host_hits") is not None
                    and current.get("host_hits") is not None
                    and current["host_hits"] >= previous["host_hits"]):
                hits = current["host_hits"] - previous["host_hits"]
            row = {
                "elapsed_s": time.monotonic() - start,
                "host_hits": hits,
                "mamba_slots_used": current.get("mamba_slots_used"),
                "kv_used_tokens": current.get("kv_used_tokens"),
                "accept_length": current.get("accept_length"),
            }
            line = ("SGLANG_FEATURE_COUNTER "
                    f"host_hits={_fmt(row['host_hits'])} "
                    f"mamba_slots_used={_fmt(row['mamba_slots_used'])} "
                    f"kv_used_tokens={_fmt(row['kv_used_tokens'])} "
                    f"accept_length={_fmt(row['accept_length'])} rank=0")
            row["line"] = line
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            print(line, flush=True)
            previous = current
            samples += 1
            next_sample += interval


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--first-long-receipt", type=Path)
    parser.add_argument("--free-after-graphs-gb", type=float)
    parser.add_argument("--capacity-poll-interval", type=float, default=5.0)
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    monitor(args.endpoint, args.server_pid, args.output, args.interval, args.max_samples,
            args.server_log, args.first_long_receipt, args.free_after_graphs_gb,
            args.capacity_poll_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
