#!/usr/bin/env python3
"""Summarize saved sglang quick-hot SGLang arms. This tool reads local JSON only."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


def _sum_values(value):
    if isinstance(value, dict):
        return sum(float(v) for v in value.values() if isinstance(v, (int, float)))
    if isinstance(value, list):
        return sum(float(v) for v in value if isinstance(v, (int, float)))
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _gauge(metrics, name):
    value = metrics.get(name)
    vals = value if isinstance(value, list) else ([value] if isinstance(value, (int, float)) else [])
    vals = [float(v) for v in vals if isinstance(v, (int, float))]
    return {"mean": sum(vals) / len(vals), "peak": max(vals), "samples": len(vals)} if vals else None


def _unique_rank_value(raw_series, name):
    series = raw_series.get(name)
    if not isinstance(series, dict) or not series:
        return None
    vals = {float(v) for v in series.values() if isinstance(v, (int, float))}
    return next(iter(vals)) if len(vals) == 1 else None


def _counter_sample_delta(samples, key):
    if len(samples) < 2:
        return None
    a, b = _sum_values(samples[0].get(key)), _sum_values(samples[-1].get(key))
    if a is None or b is None:
        return None
    if isinstance(samples[0].get(key), dict) and not samples[0][key]:
        return None
    if isinstance(samples[-1].get(key), dict) and not samples[-1][key]:
        return None
    return max(0.0, b - a)


def summarize(path: Path):
    data = json.loads(path.read_text())
    metrics = data.get("metrics") or {}
    profile = data.get("serving_profile") or {}
    command = ((profile.get("command") or {}).get("argv") or [])
    def arg_value(flag):
        try:
            return command[command.index(flag) + 1]
        except (ValueError, IndexError):
            return None

    boundary_metrics = ((data.get("boundary") or {}).get("metrics") or {})
    raw = boundary_metrics.get("raw_series") or {}
    max_total_physical = _unique_rank_value(raw, "sglang:max_total_num_tokens")
    used = _unique_rank_value(raw, "sglang:kv_used_tokens")
    evictable = _unique_rank_value(raw, "sglang:kv_evictable_tokens")
    available = _unique_rank_value(raw, "sglang:kv_available_tokens")
    virtual_capacity = None
    if None not in (used, evictable, available):
        virtual_capacity = used + evictable + available

    samples = list(data.get("metric_samples") or [])
    if boundary_metrics:
        samples.append({**boundary_metrics, "elapsed_s": (data.get("boundary") or {}).get("elapsed_s")})
    spec_values = [v for row in samples for v in (row.get("spec_accept_length") or []) if isinstance(v, (int, float))]
    status = data.get("status")
    elapsed = float(data.get("elapsed_s") or 0)
    requested = float(data.get("requested_seconds") or 0)
    errors = list(data.get("errors") or [])
    errors += [r for r in data.get("turn_records", []) if r.get("error")]
    warm = data.get("warmup") or {}
    valid = status == "completed" and not errors and elapsed >= requested
    return {
        "source": str(path), "profile": profile.get("name"), "status": status,
        "valid_measurement": valid, "requested_seconds": requested, "elapsed_seconds": elapsed,
        "workers_requested": data.get("workers"), "client_in_flight_peak": data.get("client_in_flight_request_peak"),
        "generation_tokens_per_second": metrics.get("generation_tok_s"),
        "client_ledger_generation_tokens_per_second": metrics.get("client_ledger_generation_tok_s"),
        "prefill_compute_tokens_per_second": metrics.get("prefill_compute_tok_s"),
        "prefill_cache_tokens_per_second": metrics.get("prefill_cache_tok_s"),
        "kv_used_tokens": metrics.get("kv_used_tokens"),
        "kv_evictable_tokens": metrics.get("kv_evictable_tokens"),
        "kv_pool": {"physical_max_total_tokens_per_rank": max_total_physical,
                    "virtual_capacity_tokens_observed": virtual_capacity,
                    "virtual_capacity_basis": "boundary kv_used + kv_evictable + kv_available; max_total_num_tokens is reported per rank and is not multiplied here"},
        "running": metrics.get("running"), "waiting": metrics.get("waiting"),
        "host_hit_tokens": metrics.get("host_hit_tokens_delta"),
        "host_cached_tokens": metrics.get("host_cached_tokens_delta"),
        "speculative_accept_length_gauge": {"mean": sum(spec_values)/len(spec_values), "last": spec_values[-1], "samples": len(spec_values)} if spec_values else None,
        "spec_verify_calls_sampled_delta": _counter_sample_delta(samples, "spec_verify_calls_total"),
        "retracted_requests_sampled_delta": _counter_sample_delta(samples, "retracted_requests"),
        "evicted_tokens_sampled_delta": _counter_sample_delta(samples, "evicted_tokens"),
        "counter_delta_note": "Sampled first-to-last deltas only. The run has no t=0 counter snapshot, so these can omit events before the first sample. Missing counter series stays null.",
        "error_count": len(errors), "errors": errors[:10],
        "warmup_seconds": warm.get("elapsed_s"), "warmup_completed_histories": warm.get("completed_histories"),
        "context_tokens": int(arg_value("--context-length")) if arg_value("--context-length") else None,
        "dcp_size": int(arg_value("--dcp-size")) if arg_value("--dcp-size") else None,
        "hicache_size_gib": int(arg_value("--hicache-size")) if arg_value("--hicache-size") else None,
        "command_sha256": profile.get("command_sha256"),
        "comparison_note": "120-second hot-prefix arm. Do not treat as a fair 600-second vLLM comparison.",
    }


def run(root: Path):
    files = sorted((root / "results" / "host" / "results").glob("**/quick_hot_*.json"))
    arms = []
    for path in files:
        try:
            # The prepared-case receipt also starts with quick_hot_; it is not an arm.
            data = json.loads(path.read_text())
            if data.get("schema") != "sglang.quick_hot_sglang.v1":
                continue
            arms.append(summarize(path))
        except (OSError, ValueError, TypeError) as exc:
            arms.append({"source": str(path), "valid_measurement": False, "status": "unreadable", "error": f"{type(exc).__name__}: {exc}"})
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "sglang.quick_hot_summary.v1", "arms": arms,
               "notes": ["Only completed arms with no recorded errors and elapsed time at least the requested window are valid measurements.",
                         "Quick-hot arms use a 120-second window and are not fair 600-second vLLM comparisons.",
                         "KV virtual capacity uses observed boundary used + evictable + available tokens. Per-rank max_total_num_tokens is reported separately.",
                         "Missing metrics remain null. Sampled counter deltas may omit events before the first sample."]}
    (out / "quick_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    columns = ["profile", "valid_measurement", "workers_requested", "client_in_flight_peak", "generation_tokens_per_second",
               "client_ledger_generation_tokens_per_second", "prefill_compute_tokens_per_second", "prefill_cache_tokens_per_second",
               "kv_used_mean", "kv_used_peak", "kv_evictable_mean", "kv_evictable_peak", "running_mean", "running_peak",
               "waiting_mean", "waiting_peak", "host_hit_tokens", "spec_accept_length_mean", "retractions_sampled_delta",
               "evicted_tokens_sampled_delta", "error_count", "warmup_seconds", "context_tokens", "physical_max_total_tokens_per_rank",
               "virtual_capacity_tokens_observed", "command_sha256", "source"]
    with (out / "quick_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns); w.writeheader()
        for a in arms:
            def gauge(name, part):
                return (a.get(name) or {}).get(part)
            w.writerow({"profile":a.get("profile"),"valid_measurement":a.get("valid_measurement"),"workers_requested":a.get("workers_requested"),
                "client_in_flight_peak":a.get("client_in_flight_peak"),"generation_tokens_per_second":a.get("generation_tokens_per_second"),
                "client_ledger_generation_tokens_per_second":a.get("client_ledger_generation_tokens_per_second"),
                "prefill_compute_tokens_per_second":a.get("prefill_compute_tokens_per_second"),"prefill_cache_tokens_per_second":a.get("prefill_cache_tokens_per_second"),
                "kv_used_mean":gauge("kv_used_tokens","mean"),"kv_used_peak":gauge("kv_used_tokens","peak"),
                "kv_evictable_mean":gauge("kv_evictable_tokens","mean"),"kv_evictable_peak":gauge("kv_evictable_tokens","peak"),
                "running_mean":gauge("running","mean"),"running_peak":gauge("running","peak"),"waiting_mean":gauge("waiting","mean"),"waiting_peak":gauge("waiting","peak"),
                "host_hit_tokens":a.get("host_hit_tokens"),"spec_accept_length_mean":(a.get("speculative_accept_length_gauge") or {}).get("mean"),
                "retractions_sampled_delta":a.get("retracted_requests_sampled_delta"),"evicted_tokens_sampled_delta":a.get("evicted_tokens_sampled_delta"),
                "error_count":a.get("error_count"),"warmup_seconds":a.get("warmup_seconds"),"context_tokens":a.get("context_tokens"),
                "physical_max_total_tokens_per_rank":(a.get("kv_pool") or {}).get("physical_max_total_tokens_per_rank"),
                "virtual_capacity_tokens_observed":(a.get("kv_pool") or {}).get("virtual_capacity_tokens_observed"),"command_sha256":a.get("command_sha256"),"source":a.get("source")})
    lines = ["# Quick hot arm summary", "", "These are 120-second hot-prefix arms. They are not fair 600-second vLLM comparisons.", "",
             "`KV used` is the SGLang virtual-token gauge. `Physical max` is the per-rank `max_total_num_tokens` value. `Virtual capacity` is boundary used + evictable + available.", "",
             "| Profile | Valid | Workers / peak | Gen tok/s | Prefill compute tok/s | Prefill cache tok/s | KV used mean / peak | KV evictable mean / peak | Running mean / peak | Waiting mean / peak | Host hit tokens | Accept length gauge mean | Retractions* | Evicted tokens* | Errors | Warmup s | Context | Physical max/rank | Virtual capacity |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(x):
        if x is None: return "—"
        if isinstance(x, float): return f"{x:.1f}"
        return str(x)
    for a in arms:
        lines.append("| " + " | ".join([fmt(a.get("profile")), str(bool(a.get("valid_measurement"))),
            f"{fmt(a.get('workers_requested'))} / {fmt(a.get('client_in_flight_peak'))}", fmt(a.get("generation_tokens_per_second")),
            fmt(a.get("prefill_compute_tokens_per_second")),fmt(a.get("prefill_cache_tokens_per_second")),
            f"{fmt((a.get('kv_used_tokens') or {}).get('mean'))} / {fmt((a.get('kv_used_tokens') or {}).get('peak'))}",
            f"{fmt((a.get('kv_evictable_tokens') or {}).get('mean'))} / {fmt((a.get('kv_evictable_tokens') or {}).get('peak'))}",
            f"{fmt((a.get('running') or {}).get('mean'))} / {fmt((a.get('running') or {}).get('peak'))}",
            f"{fmt((a.get('waiting') or {}).get('mean'))} / {fmt((a.get('waiting') or {}).get('peak'))}",fmt(a.get("host_hit_tokens")),
            fmt((a.get("speculative_accept_length_gauge") or {}).get("mean")),fmt(a.get("retracted_requests_sampled_delta")),
            fmt(a.get("evicted_tokens_sampled_delta")),fmt(a.get("error_count")),fmt(a.get("warmup_seconds")),fmt(a.get("context_tokens")),
            fmt((a.get("kv_pool") or {}).get("physical_max_total_tokens_per_rank")),fmt((a.get("kv_pool") or {}).get("virtual_capacity_tokens_observed"))]) + " |")
    lines += ["", "*Counter changes use the first and last available samples. The quick result has no counter snapshot at arm start, so these values can omit early events. A missing counter stays unavailable.",
              "", "Host hits are summed across exported metric series. SGLang exports zero on non-owning TP ranks for this counter, so this is the reported aggregate.", ""]
    (out / "QUICK_SUMMARY.md").write_text("\n".join(lines))
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("experiment_root", type=Path)
    a=p.parse_args(); result=run(a.experiment_root)
    print(f"arms={len(result['arms'])} valid={sum(bool(x.get('valid_measurement')) for x in result['arms'])}")

if __name__ == "__main__": main()
