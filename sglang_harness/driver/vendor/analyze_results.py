#!/usr/bin/env python3
"""Summarize complete sglang SGLang replay arms without GPU dependencies."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

WINDOW_SECONDS = 600.0
SCHEMA = "sglang.arm_summary.v2"


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean(values):
    vals = [float(v) for v in values if _number(v)]
    return sum(vals) / len(vals) if vals else None


def _max(values):
    vals = [float(v) for v in values if _number(v)]
    return max(vals) if vals else None


def _sample_value(sample, key):
    values = sample.get(key)
    if isinstance(values, list):
        # A gauge can be emitted once per TP rank. Use the largest rank value
        # at each time; token positions are replicated, so do not sum ranks.
        return _max(values)
    return float(values) if _number(values) else None


def _series_summary(data, key):
    values = [_sample_value(sample, key) for sample in data.get("samples", [])
              if isinstance(sample, dict)]
    values = [value for value in values if value is not None]
    return {"mean": _mean(values), "peak": _max(values), "samples": len(values)}


def _raw_metric_max(sample, name):
    raw = sample.get("raw_series")
    series = raw.get(name) if isinstance(raw, dict) else None
    return _max(list(series.values())) if isinstance(series, dict) else None


def _sample_metric_max(sample, field, metric_name):
    value = _sample_value(sample, field)
    return value if value is not None else _raw_metric_max(sample, metric_name)


def _kv_capacity(data):
    """Keep physical rows and DCP virtual capacity distinct in the summary."""
    physical_values, gauge_sums, utilization = [], [], []
    for sample in data.get("samples", []):
        if not isinstance(sample, dict):
            continue
        physical = _sample_metric_max(sample, "max_total_num_tokens", "sglang:max_total_num_tokens")
        if physical is not None:
            physical_values.append(physical)
        parts = [
            _sample_metric_max(sample, "kv_available_tokens", "sglang:kv_available_tokens"),
            _sample_value(sample, "kv_evictable_tokens"),
            _sample_value(sample, "kv_used_tokens"),
        ]
        if all(value is not None for value in parts):
            gauge_sum = sum(parts)
            gauge_sums.append(gauge_sum)
            denominator = max(physical or 0, gauge_sum)
            if denominator > 0:
                utilization.append(100.0 * parts[2] / denominator)
    resolved = max(physical_values + gauge_sums) if physical_values or gauge_sums else None
    if gauge_sums and (not physical_values or max(gauge_sums) > max(physical_values)):
        source = "available_plus_evictable_plus_used_gauges"
    elif physical_values:
        source = "sglang_max_total_num_tokens"
    else:
        source = None
    return {
        "capacity_tokens": resolved,
        "max_total_num_tokens_metric_peak": _max(physical_values),
        "gauge_sum_capacity_tokens_peak": _max(gauge_sums),
        "capacity_source": source,
        "active_usage_peak_percent": _max(utilization),
    }


def _client_peak(data):
    value = data.get("client_in_flight_request_peak")
    if _number(value):
        return int(value)
    intervals = []
    for record in data.get("turn_records", []):
        if not isinstance(record, dict):
            continue
        start, end = record.get("client_request_start_s"), record.get("client_request_end_s")
        if _number(start) and _number(end) and end >= start:
            intervals.append((float(start), 1))
            intervals.append((float(end), -1))
    if not intervals:
        return None
    current = peak = 0
    for _, change in sorted(intervals, key=lambda point: (point[0], point[1])):
        current += change
        peak = max(peak, current)
    return peak


def _ledger_rate(data):
    value = data.get("generation_tok_s_client_ledger")
    if _number(value):
        return float(value)
    totals = [record.get("completion_tokens") for record in data.get("turn_records", [])
              if isinstance(record, dict) and _number(record.get("completion_tokens"))]
    if not totals:
        return None
    elapsed = data.get("elapsed_s")
    if not _number(elapsed) or elapsed <= 0:
        return None
    return sum(float(value) for value in totals) / min(float(elapsed), WINDOW_SECONDS)


def _acceptance(data):
    completions, verifies = [], []
    for record in data.get("turn_records", []):
        if not isinstance(record, dict):
            continue
        completion = record.get("completion_tokens")
        verify = record.get("spec_verify_ct")
        if _number(completion) and _number(verify):
            completions.append(float(completion))
            verifies.append(float(verify))
    return {
        "completion_tokens_observed": sum(completions) if completions else None,
        "spec_verify_ct_observed": sum(verifies) if verifies else None,
        "completion_tokens_per_verify": (sum(completions) / sum(verifies)
                                         if verifies and sum(verifies) > 0 else None),
        "records_with_both": len(completions),
        "spec_accept_length_gauge_boundary": data.get("spec_accept_length_boundary"),
    }


def _stage_means(data):
    stages = data.get("per_stage_req_latency_seconds_delta")
    if not isinstance(stages, dict):
        return None
    result = {}
    for stage, values in stages.items():
        result[stage] = values.get("mean_seconds") if isinstance(values, dict) else None
    return result or None


def _record_mean(data, key):
    records = data.get("turn_records")
    values = [record.get(key) for record in records or []
              if isinstance(record, dict) and _number(record.get(key))]
    return {"mean_seconds": _mean(values), "observation_count": len(values)}


def summarize_arm(path: Path, data: dict) -> dict:
    errors = data.get("errors")
    records = data.get("turn_records")
    error_count = len(errors) if isinstance(errors, list) else None
    turn_error_count = (sum(1 for record in records if isinstance(record, dict) and record.get("error"))
                        if isinstance(records, list) else None)
    no_errors = (isinstance(errors, list) and not errors and
                 isinstance(records, list) and turn_error_count == 0)
    elapsed = data.get("elapsed_s")
    valid_measurement = (data.get("status") == "completed" and no_errors and
                         _number(elapsed) and elapsed >= WINDOW_SECONDS)
    queue = data.get("queue_time_seconds_delta")
    if not isinstance(queue, dict):
        queue = None
    acceptance = _acceptance(data)
    kv_capacity = _kv_capacity(data)
    command_sha = data.get("command_sha256")
    if command_sha is None:
        profile = data.get("serving_profile")
        if isinstance(profile, dict):
            command_sha = profile.get("command_sha256")
    return {
        "arm": path.parent.name,
        "source_file": str(path),
        "status": data.get("status"),
        "requested_seconds": data.get("requested_seconds"),
        "elapsed_seconds": data.get("elapsed_s"),
        "valid_measurement": bool(valid_measurement),
        "requested_workers": data.get("workers"),
        "peak_client_in_flight": _client_peak(data),
        "profile_command_sha256": command_sha,
        "generation_tok_s": data.get("generation_tok_s"),
        "prefill_tok_s": data.get("prefill_tok_s"),
        "client_ledger_generation_tok_s": _ledger_rate(data),
        "active_kv_tokens_mean": _series_summary(data, "kv_used_tokens")["mean"],
        "active_kv_tokens_peak": _series_summary(data, "kv_used_tokens")["peak"],
        "active_kv_sample_count": _series_summary(data, "kv_used_tokens")["samples"],
        "kv_capacity_tokens": kv_capacity["capacity_tokens"],
        "kv_capacity_max_total_metric_peak": kv_capacity["max_total_num_tokens_metric_peak"],
        "kv_capacity_gauge_sum_tokens_peak": kv_capacity["gauge_sum_capacity_tokens_peak"],
        "kv_capacity_source": kv_capacity["capacity_source"],
        "active_kv_usage_peak_percent": kv_capacity["active_usage_peak_percent"],
        "evictable_kv_tokens_mean": _series_summary(data, "kv_evictable_tokens")["mean"],
        "evictable_kv_tokens_peak": _series_summary(data, "kv_evictable_tokens")["peak"],
        "running_requests_mean": _series_summary(data, "running")["mean"],
        "running_requests_peak": _series_summary(data, "running")["peak"],
        "waiting_requests_mean": _series_summary(data, "waiting")["mean"],
        "waiting_requests_peak": _series_summary(data, "waiting")["peak"],
        "queue_latency_mean_seconds": queue.get("mean_seconds") if queue else None,
        "queue_latency_sum_seconds": queue.get("sum_seconds_delta") if queue else None,
        "queue_latency_count": queue.get("count_delta") if queue else None,
        "native_stage_latency_mean_seconds": _stage_means(data),
        "server_inference_elapsed": _record_mean(data, "server_inference_elapsed_s"),
        "server_prefill_elapsed": _record_mean(data, "server_prefill_elapsed_s"),
        "server_e2e_latency": _record_mean(data, "server_e2e_latency_s"),
        "retracted_requests_delta": data.get("preemptions_retracted_requests_delta"),
        "evicted_tokens_delta": data.get("evicted_tokens_delta"),
        "cached_tokens_device_delta": data.get("cached_tokens_device_delta"),
        "cached_tokens_host_delta": data.get("cached_tokens_host_delta"),
        "effective_device_hit_tokens_delta": data.get("effective_device_hit_tokens_delta"),
        "effective_host_hit_tokens_delta": data.get("effective_host_hit_tokens_delta"),
        "completion_tokens_per_spec_verify": acceptance["completion_tokens_per_verify"],
        "acceptance_completion_tokens_observed": acceptance["completion_tokens_observed"],
        "acceptance_spec_verify_ct_observed": acceptance["spec_verify_ct_observed"],
        "acceptance_records_with_both": acceptance["records_with_both"],
        "spec_accept_length_gauge_boundary": acceptance["spec_accept_length_gauge_boundary"],
        "error_count": error_count,
        "turn_error_count": turn_error_count,
        "error_details": errors if isinstance(errors, list) else None,
    }


def collect(experiment_root: Path) -> dict:
    results_root = experiment_root / "results"
    source_root = results_root / "host" / "results"
    arms = []
    excluded = []
    for path in sorted(source_root.rglob("replay_sglang_*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            excluded.append({"source_file": str(path), "reason": f"unreadable: {type(exc).__name__}"})
            continue
        if not isinstance(data, dict):
            excluded.append({"source_file": str(path), "reason": "not a JSON object"})
            continue
        seconds = data.get("requested_seconds")
        if not _number(seconds) or abs(float(seconds) - WINDOW_SECONDS) > 1e-6:
            excluded.append({"source_file": str(path), "reason": "not a 600-second arm",
                             "requested_seconds": seconds})
            continue
        arms.append(summarize_arm(path, data))
    return {
        "schema": SCHEMA,
        "window_seconds": WINDOW_SECONDS,
        "arms": arms,
        "excluded_files": excluded,
        "notes": [
            "Only replay files with requested_seconds=600 are included; 30-second probes are listed as excluded.",
            "KV gauges use the maximum rank value per sample. TP ranks report the same token positions; do not sum them.",
            "KV capacity is the larger observed value from max_total_num_tokens and available+evictable+used gauges. The API metric can report physical rows on DCP; the gauge sum can report virtual slots. Both values and the selected denominator are included.",
            "Counter deltas come from the replay result and may aggregate controller series across four TP ranks.",
            "Native latency values are per-stage histogram means, not end-to-end request latency.",
            "Request latency means use only turn records that contain each native latency value; each mean includes its observation count.",
            "valid_measurement is true only for completed 600-second runs with no arm or turn errors.",
            "A null value means the source replay did not report the metric.",
        ],
    }


def _csv_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return "" if value is None else value


def write_outputs(experiment_root: Path) -> dict:
    result = collect(experiment_root)
    output_root = experiment_root / "results"
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "arm_summary.json"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    rows = result["arms"]
    csv_path = output_root / "arms.csv"
    fields = list(rows[0]) if rows else [
        "arm", "source_file", "status", "requested_seconds", "elapsed_seconds",
        "valid_measurement", "requested_workers", "peak_client_in_flight",
        "profile_command_sha256", "generation_tok_s", "prefill_tok_s",
        "client_ledger_generation_tok_s", "active_kv_tokens_mean", "active_kv_tokens_peak",
        "kv_capacity_tokens", "kv_capacity_max_total_metric_peak", "kv_capacity_gauge_sum_tokens_peak",
        "kv_capacity_source", "active_kv_usage_peak_percent",
        "evictable_kv_tokens_mean", "evictable_kv_tokens_peak",
        "running_requests_mean", "running_requests_peak", "waiting_requests_mean",
        "waiting_requests_peak", "queue_latency_mean_seconds",
        "native_stage_latency_mean_seconds", "server_inference_elapsed",
        "server_prefill_elapsed", "server_e2e_latency", "retracted_requests_delta",
        "evicted_tokens_delta", "effective_device_hit_tokens_delta",
        "effective_host_hit_tokens_delta", "completion_tokens_per_spec_verify",
        "spec_accept_length_gauge_boundary", "error_count", "turn_error_count", "error_details",
    ]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: _csv_value(value) for key, value in row.items()} for row in rows)

    md_path = output_root / "ARMS.md"
    columns = ["arm", "status", "valid", "workers/peak", "gen tok/s", "prefill tok/s",
               "ledger tok/s", "active KV mean/peak", "evictable KV mean/peak",
               "KV capacity resolved (max-total metric/gauge sum)", "active KV peak %",
               "running mean/peak", "waiting mean/peak", "queue mean s",
               "stage latency means s", "server inference mean (n)",
               "server prefill mean (n)", "server e2e mean (n)",
               "retracted", "evicted tokens", "host hits",
               "accept tokens/verify", "accept gauge", "errors", "command SHA"]
    lines = ["# SGLang replay arms", "",
             "Only 600-second arms appear below. The 30-second probes are excluded.", "",
             "KV values use the maximum rank value per sample. Evictable cache rows are separate from active KV rows.",
             "Capacity shows the selected denominator plus the max-total metric and cache-gauge sum. On DCP builds, the max-total metric can report physical rows and the gauge sum can expose virtual capacity.",
             "Counter deltas may aggregate controller metrics across four TP ranks. Stage latency is not end-to-end latency.",
             "valid=false means the arm failed, had errors, or did not complete the 600-second window.", ""]
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        fmt = lambda key: "null" if row.get(key) is None else str(row.get(key))
        latency_cell = lambda key: (
            f"{row[key]['mean_seconds']} (n={row[key]['observation_count']})"
            if isinstance(row.get(key), dict) and row[key].get("mean_seconds") is not None
            else f"null (n={row[key]['observation_count']})" if isinstance(row.get(key), dict)
            else "null")
        cells = [
            fmt("arm"), fmt("status"), fmt("valid_measurement"),
            f"{fmt('requested_workers')}/{fmt('peak_client_in_flight')}",
            fmt("generation_tok_s"), fmt("prefill_tok_s"), fmt("client_ledger_generation_tok_s"),
            f"{fmt('active_kv_tokens_mean')}/{fmt('active_kv_tokens_peak')}",
            f"{fmt('evictable_kv_tokens_mean')}/{fmt('evictable_kv_tokens_peak')}",
            f"{fmt('kv_capacity_tokens')} ({fmt('kv_capacity_max_total_metric_peak')}/{fmt('kv_capacity_gauge_sum_tokens_peak')})",
            fmt("active_kv_usage_peak_percent"),
            f"{fmt('running_requests_mean')}/{fmt('running_requests_peak')}",
            f"{fmt('waiting_requests_mean')}/{fmt('waiting_requests_peak')}",
            fmt("queue_latency_mean_seconds"),
            _csv_value(row.get("native_stage_latency_mean_seconds")) or "null",
            latency_cell("server_inference_elapsed"),
            latency_cell("server_prefill_elapsed"),
            latency_cell("server_e2e_latency"),
            fmt("retracted_requests_delta"), fmt("evicted_tokens_delta"),
            f"dev={fmt('effective_device_hit_tokens_delta')},host={fmt('effective_host_hit_tokens_delta')}",
            fmt("completion_tokens_per_spec_verify"), fmt("spec_accept_length_gauge_boundary"),
            fmt("error_count"), fmt("profile_command_sha256"),
        ]
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in cells) + " |")
    lines.extend(["", "## Excluded probes", ""])
    short = [item for item in result["excluded_files"] if item.get("reason") == "not a 600-second arm"]
    if short:
        lines.extend(f"- `{item['source_file']}`: requested {item.get('requested_seconds')} s." for item in short)
    else:
        lines.append("None found.")
    lines.extend(["", "## Notes", ""])
    lines.extend(f"- {note}" for note in result["notes"])
    md_path.write_text("\n".join(lines) + "\n")
    return {"summary": result, "paths": {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_root", type=Path,
                        help="sglang directory that contains results/host/results")
    args = parser.parse_args()
    output = write_outputs(args.experiment_root.resolve())
    print(json.dumps(output["paths"], sort_keys=True))


if __name__ == "__main__":
    main()
