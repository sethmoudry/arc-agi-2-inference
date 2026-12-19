#!/usr/bin/env python3
"""Replay sglang common ARC histories through SGLang's native /generate API."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import pathlib
import re
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
from urllib.parse import urlsplit

CONTEXT_CAP = 100_000
DEFAULT_SECONDS = 600
IMAGE_START = 248053
IMAGE_TOKEN = 248056
IMAGE_END = 248054


def _content_parts(content):
    if isinstance(content, str):
        return [("text", content)]
    parts = []
    for part in content or []:
        if isinstance(part, str):
            parts.append(("text", part))
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(("text", part.get("text", "")))
        elif isinstance(part, dict) and part.get("type") in ("image_url", "image"):
            image = part.get("image_url", part.get("image"))
            if isinstance(image, dict):
                image = image.get("url") or image.get("data")
            if image is not None:
                parts.append(("image", image))
    return parts


def images_from_messages(messages):
    images = []
    for message in messages:
        for kind, value in _content_parts(message.get("content")):
            if kind == "image":
                if not isinstance(value, str) or not value.startswith("data:image/png;base64,"):
                    raise ValueError("replay corpus image is not a PNG data URL")
                images.append(value)
    if len(images) > 32:
        raise ValueError("render route accepts at most 32 images")
    return images


def compact_image_ids(ids):
    """Collapse rendered Qwen image spans to SGLang's native input form."""
    out = []
    count = 0
    i = 0
    while i < len(ids):
        if ids[i] == IMAGE_START and i + 1 < len(ids) and ids[i + 1] == IMAGE_TOKEN:
            out.extend((IMAGE_START, IMAGE_TOKEN))
            count += 1
            i += 2
            while i < len(ids) and ids[i] == IMAGE_TOKEN:
                i += 1
            if i >= len(ids) or ids[i] != IMAGE_END:
                raise ValueError("invalid rendered image token span")
        elif ids[i] == IMAGE_TOKEN:
            raise ValueError("unexpected image token outside image span")
        else:
            out.append(ids[i])
            i += 1
    return out, count


def build_render_payload(messages, target, temperature, request_id=None):
    return {
        "model": "flashnext", "messages": messages,
        "temperature": float(temperature), "top_p": 0.95, "top_k": 20,
        "max_tokens": int(target["completion_tokens"]), "stream": False,
        "chat_template_kwargs": {"preserve_thinking": True, "reasoning_effort": "xhigh"},
    }


def build_payload(rendered_ids, messages, target, temperature, request_id=None,
                  return_prompt_token_ids=True):
    images = images_from_messages(messages)
    if not isinstance(rendered_ids, list) or not rendered_ids or any(type(token) is not int or token < 0 for token in rendered_ids):
        raise ValueError("render route returned invalid token IDs")
    compact_ids, image_count = compact_image_ids(rendered_ids)
    if image_count != len(images):
        raise ValueError("rendered image spans do not match input images")
    sampling = {
        "max_new_tokens": int(target["completion_tokens"]),
        "temperature": float(temperature),
        "top_p": 0.95,
        "top_k": 20,
        "sampling_seed": int(target["seed"]),
    }
    if sampling["max_new_tokens"] < 1 or sampling["max_new_tokens"] > CONTEXT_CAP:
        raise ValueError("completion target is outside the 100,000-token cap")
    payload = {
        "input_ids": compact_ids,
        "sampling_params": sampling,
        "rid": request_id or uuid.uuid4().hex,
        "stream": False,
        "return_prompt_token_ids": bool(return_prompt_token_ids),
    }
    if images:
        payload["image_data"] = images
    return payload, image_count


def parse_prometheus(text):
    """Return metric samples as metric -> label tuple -> float."""
    rows = {}
    pattern = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)(?:\s+\d+)?$")
    label_re = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')
    for line in text.splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        labels = tuple(sorted((k, bytes(v, "utf-8").decode("unicode_escape")) for k, v in label_re.findall(match.group(2) or "")))
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        rows.setdefault(match.group(1), {})[labels] = value
    return rows


def metric_totals(rows):
    """Sum counters; report min/max/mean for gauges with device labels."""
    output = {}
    for name, series in rows.items():
        values = list(series.values())
        if not values:
            continue
        if name.endswith("_total") or name.endswith("_count"):
            output[name] = sum(values)
        else:
            output[name] = {"min": min(values), "max": max(values), "mean": sum(values) / len(values), "devices": len(values)}
    return output


def read_metrics(base_url, timeout=10):
    request = urllib.request.Request(base_url.rstrip("/") + "/metrics")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return parse_prometheus(response.read().decode("utf-8", "replace"))


def _metric_values(rows, *names):
    for name in names:
        if name in rows:
            return list(rows[name].values())
    return []


def _counter_series(rows, name, label=None, value=None):
    selected = {}
    for labels, count in rows.get(name, {}).items():
        label_values = dict(labels)
        if label is not None and label_values.get(label) != value:
            continue
        selected[json.dumps(label_values, sort_keys=True, separators=(",", ":"))] = count
    return selected


def _histogram_component_series(rows, name, component, group_label=None):
    """Collect histogram sums/counts by full label set or one requested group."""
    output = {}
    for labels, number in rows.get(f"{name}_{component}", {}).items():
        label_values = dict(labels)
        key = label_values.get(group_label) if group_label else json.dumps(
            label_values, sort_keys=True, separators=(",", ":"))
        if key is None:
            continue
        output[key] = output.get(key, 0.0) + number
    return output


def _metric_snapshot(base_url):
    rows = read_metrics(base_url)
    totals = metric_totals(rows)
    return {
        "raw": totals,
        "raw_series": {
            name: {json.dumps(dict(labels), sort_keys=True, separators=(",", ":")): value
                   for labels, value in series.items()}
            for name, series in rows.items()
        },
        "generation_tok_s": _metric_values(rows, "sglang:gen_throughput"),
        "running": _metric_values(rows, "sglang:num_running_reqs", "sglang:num_running_requests"),
        "waiting": _metric_values(rows, "sglang:num_queue_reqs", "sglang:num_waiting_requests"),
        "kv_used_tokens": _metric_values(rows, "sglang:kv_used_tokens", "sglang:num_used_tokens"),
        "kv_evictable_tokens": _metric_values(rows, "sglang:kv_evictable_tokens"),
        "kv_token_usage": _metric_values(rows, "sglang:token_usage"),
        "host_cached_tokens": _metric_values(rows, "sglang:hicache_host_used_tokens"),
        "host_cache_total_tokens": _metric_values(rows, "sglang:hicache_host_total_tokens"),
        "host_mamba_used_tokens": _metric_values(rows, "sglang:hicache_host_mamba_used_tokens",
                                                  "sglang:mamba_host_used_tokens"),
        "host_mamba_total_tokens": _metric_values(rows, "sglang:hicache_host_mamba_total_tokens",
                                                   "sglang:mamba_host_total_tokens"),
        "mamba_used_tokens": _metric_values(rows, "sglang:mamba_used_tokens"),
        "mamba_available_tokens": _metric_values(rows, "sglang:mamba_available_tokens"),
        "mamba_evictable_tokens": _metric_values(rows, "sglang:mamba_evictable_tokens"),
        "realtime_decode_tokens_total": _counter_series(rows, "sglang:realtime_tokens_total", "mode", "decode"),
        "realtime_prefill_compute_tokens_total": _counter_series(rows, "sglang:realtime_tokens_total", "mode", "prefill_compute"),
        "realtime_prefill_cache_tokens_total": _counter_series(rows, "sglang:realtime_tokens_total", "mode", "prefill_cache"),
        "effective_device_hit_tokens_total": _counter_series(rows, "sglang:prefill_effective_tokens_total", "mode", "device_hit"),
        "effective_host_hit_tokens_total": _counter_series(rows, "sglang:prefill_effective_tokens_total", "mode", "host_hit"),
        "spec_verify_calls_total": _counter_series(rows, "sglang:spec_verify_calls_total"),
        "cached_tokens_device_total": _counter_series(rows, "sglang:cached_tokens_total", "cache_source", "device"),
        "cached_tokens_host_total": _counter_series(rows, "sglang:cached_tokens_total", "cache_source", "host"),
        "spec_accept_length": _metric_values(rows, "sglang:spec_accept_length"),
        "spec_num_draft_tokens": _metric_values(rows, "sglang:spec_num_draft_tokens"),
        "retracted_requests": _counter_series(rows, "sglang:num_retracted_requests_total"),
        "evicted_tokens": _counter_series(rows, "sglang:evicted_tokens_total"),
        "prompt_tokens_total": _counter_series(rows, "sglang:prompt_tokens_total"),
        "cached_tokens_total": _counter_series(rows, "sglang:cached_tokens_total"),
        "generation_tokens_total": _counter_series(rows, "sglang:generation_tokens_total"),
        "queue_time_sum": _histogram_component_series(rows, "sglang:queue_time_seconds", "sum"),
        "queue_time_count": _histogram_component_series(rows, "sglang:queue_time_seconds", "count"),
        "stage_latency_sum": _histogram_component_series(
            rows, "sglang:per_stage_req_latency_seconds", "sum", "stage"),
        "stage_latency_count": _histogram_component_series(
            rows, "sglang:per_stage_req_latency_seconds", "count", "stage"),
    }


def _map_delta(before, after):
    """Compute non-negative counter deltas; an absent label has baseline zero."""
    before = before if isinstance(before, dict) else {}
    after = after if isinstance(after, dict) else {}
    if not before and not after:
        return None
    return {key: max(0.0, after.get(key, 0.0) - before.get(key, 0.0))
            for key in set(before) | set(after)}


def _histogram_delta(before, after, sum_key, count_key):
    sums = _map_delta(before.get(sum_key, {}) if before else {},
                      after.get(sum_key, {}) if after else {})
    counts = _map_delta(before.get(count_key, {}) if before else {},
                        after.get(count_key, {}) if after else {})
    if sums is None and counts is None:
        return None
    sums, counts = sums or {}, counts or {}
    groups = {}
    for key in set(sums) | set(counts):
        total = sums.get(key, 0.0)
        count = counts.get(key, 0.0)
        groups[key] = {"sum_seconds_delta": total, "count_delta": count,
                       "mean_seconds": total / count if count > 0 else None}
    return groups


def _post_json(url, payload, timeout):
    body = json.dumps(payload, separators=(",", ":")).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw[:200]!r}")
        return json.loads(raw)


def _request_raw(url, payload=None, timeout=30, method=None):
    data = None if payload is None else json.dumps(payload, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8", "replace")


def _gauge_max(values):
    return max(values) if values else None


def drain_and_flush(base_url, timeout=180):
    """Wait for an idle server, then flush its prefix cache."""
    started = time.monotonic()
    last = None
    while time.monotonic() - started < timeout:
        last = _metric_snapshot(base_url)
        running = _gauge_max(last["running"])
        waiting = _gauge_max(last["waiting"])
        if running is None or waiting is None:
            raise RuntimeError("SGLang running/waiting metrics are unavailable; cache reset is unsafe")
        if running == 0 and waiting == 0:
            break
        time.sleep(1)
    else:
        raise TimeoutError(f"server did not drain before cache reset; last running={running}, waiting={waiting}")
    status, body = _request_raw(base_url.rstrip("/") + "/flush_cache?timeout=30", timeout=40, method="POST")
    if status != 200:
        raise RuntimeError(f"/flush_cache returned HTTP {status}: {body[:200]}")
    return {"drain_elapsed_s": time.monotonic() - started, "running": running, "waiting": waiting,
            "flush_http_status": status, "flush_response": body.strip()[:300]}


def _abort_request(base_url, request_id):
    try:
        return _request_raw(base_url.rstrip("/") + "/abort_request", {"rid": request_id}, timeout=10, method="POST")
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:160]}"


def _stream_generate(base_url, payload, deadline, active, lock):
    """Read native SSE output IDs until completion or the timed boundary."""
    parsed = urlsplit(base_url)
    conn_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_type(parsed.hostname, parsed.port, timeout=5)
    request_id = payload["rid"]
    state = {"output_ids": [], "meta_info": {}, "prompt_token_ids": None,
             "text": "", "finished": False, "intentional_boundary_cutoff": False}
    with lock:
        active[request_id] = conn
    try:
        conn.connect()
        body = json.dumps(payload, separators=(",", ":")).encode()
        conn.request("POST", (parsed.path.rstrip("/") + "/generate") or "/generate", body=body,
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"/generate HTTP {response.status}: {response.read(256)!r}")
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                state["intentional_boundary_cutoff"] = True
                break
            if conn.sock:
                conn.sock.settimeout(max(0.001, remaining))
            try:
                raw = response.readline()
            except (socket.timeout, TimeoutError):
                # A read timeout spans the remaining timed window. Do not read
                # again from http.client's buffered response after its socket
                # timed out; the monitor also shuts this socket at the boundary.
                state["intentional_boundary_cutoff"] = True
                break
            if not raw:
                if time.monotonic() >= deadline:
                    state["intentional_boundary_cutoff"] = True
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                state["finished"] = True
                break
            event = json.loads(data)
            if isinstance(event.get("error"), dict):
                raise RuntimeError(str(event["error"].get("message", event["error"]))[:240])
            if event.get("prompt_token_ids") is not None:
                state["prompt_token_ids"] = event["prompt_token_ids"]
            meta = event.get("meta_info")
            if isinstance(meta, dict):
                state["meta_info"].update(meta)
                if meta.get("finish_reason") is not None:
                    state["finished"] = True
            event_text = event.get("text")
            if isinstance(event_text, str):
                if event_text.startswith(state["text"]):
                    state["text"] = event_text
                else:
                    state["text"] += event_text
            chunk = event.get("output_ids") or []
            if chunk:
                current = state["output_ids"]
                if len(chunk) >= len(current) and current == chunk[:len(current)]:
                    state["output_ids"] = list(chunk)
                else:
                    current.extend(chunk)
            if time.monotonic() >= deadline:
                state["intentional_boundary_cutoff"] = True
                break
    except Exception:
        if time.monotonic() >= deadline:
            state["intentional_boundary_cutoff"] = True
        else:
            raise
    finally:
        with lock:
            active.pop(request_id, None)
        conn.close()
    return state


def _read_corpus(path):
    raw = pathlib.Path(path).read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("corpus has no histories")
    if any(not isinstance(row.get("final_request_messages"), list) or not isinstance(row.get("generation_targets"), list) for row in rows):
        raise ValueError("corpus row is missing recorded messages or generation targets")
    for row in rows:
        for target in row["generation_targets"]:
            n = int(target["completion_tokens"])
            if n < 1 or n > CONTEXT_CAP:
                raise ValueError(f"target for {row.get('task_id')} exceeds the 100,000-token cap")
    return rows, {"path": str(pathlib.Path(path)), "sha256": hashlib.sha256(raw).hexdigest(), "histories": len(rows)}


def _token_ids_sha256(ids):
    if not isinstance(ids, list) or any(type(token) is not int for token in ids):
        return None
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def run_replay(base_url, corpus_path, workers, seconds=600, outdir="results", sample_interval=10.0,
               return_prompt_token_ids=True):
    """Run worker-rotated multi-turn histories for a fixed timed window."""
    if workers < 1:
        raise ValueError("workers must be at least one")
    if seconds <= 0 or sample_interval <= 0:
        raise ValueError("seconds and sample_interval must be positive")
    corpus, corpus_source = _read_corpus(corpus_path)
    base_url = base_url.rstrip("/")
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        reset_receipt = drain_and_flush(base_url)
    except Exception as exc:
        result = {"schema": "sglang.sglang_replay.v1", "status": "failed_preflight",
                  "base_url": base_url, "workers": workers, "requested_seconds": seconds,
                  "return_prompt_token_ids": bool(return_prompt_token_ids),
                  "corpus_source": corpus_source, "cache_reset": {"success": False,
                  "error": f"{type(exc).__name__}: {str(exc)[:300]}"}, "turn_records": [], "errors": []}
        path = outdir / f"replay_sglang_{workers}_{int(time.time())}.json"
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        result["result_path"] = str(path)
        print("SGLANG_REPLAY " + json.dumps(result, sort_keys=True), flush=True)
        return result
    start_metrics_at = time.monotonic()
    before = _metric_snapshot(base_url)
    begin = time.monotonic()
    deadline = begin + seconds
    lock = threading.Lock()
    records, errors, samples = [], [], []
    stop = threading.Event()
    active = {}
    client_active = {}
    client_request_peak = 0
    boundary = {}

    def start_client_request(request_id, started):
        nonlocal client_request_peak
        with lock:
            client_active[request_id] = started
            client_request_peak = max(client_request_peak, len(client_active))
            return len(client_active)

    def record_client_request(record, request_id, started, in_flight_at_start):
        ended = time.monotonic()
        record["client_request_start_s"] = started - begin
        record["client_request_end_s"] = ended - begin
        record["client_request_elapsed_s"] = ended - started
        with lock:
            record["client_in_flight_at_start"] = in_flight_at_start
            client_active.pop(request_id, None)
            records.append(record)

    def monitor():
        while not stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining > 0:
                if stop.wait(min(sample_interval, remaining)):
                    return
                if time.monotonic() < deadline:
                    stamp = time.monotonic()
                    try:
                        snapshot = _metric_snapshot(base_url)
                        with lock:
                            samples.append({"elapsed_s": stamp - begin, **snapshot})
                    except Exception as exc:
                        with lock:
                            errors.append({"stage": "metrics", "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
                continue
            stamp = time.monotonic()
            try:
                snapshot = _metric_snapshot(base_url)
                boundary.update(metrics=snapshot, snapshot_start=stamp, snapshot_end=time.monotonic(),
                                elapsed_s=time.monotonic() - begin)
                with lock:
                    samples.append({"elapsed_s": stamp - begin, **snapshot})
            except Exception as exc:
                with lock:
                    errors.append({"stage": "boundary_metrics", "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
            with lock:
                outstanding = list(active.items())
                for _, connection in outstanding:
                    try:
                        if connection.sock:
                            connection.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            abort_results = []
            for request_id, _ in outstanding:
                abort_results.append({"rid": request_id, "result": _abort_request(base_url, request_id)})
            boundary["abort_requests"] = abort_results
            return

    def worker(worker_id):
        item = worker_id
        while time.monotonic() < deadline:
            row = corpus[item % len(corpus)]
            messages = row["final_request_messages"]
            targets = row["generation_targets"]
            count = 0
            for idx, message in enumerate(messages):
                if message.get("role") != "user":
                    continue
                if count >= len(targets):
                    with lock:
                        errors.append({"worker": worker_id, "task_id": row.get("task_id"), "error": "fewer targets than user turns"})
                    break
                target = targets[count]
                count += 1
                if time.monotonic() >= deadline:
                    return
                prompt_messages = messages[:idx + 1]
                started = time.monotonic()
                request_id = f"sglang-{worker_id}-{item}-{count}-{uuid.uuid4().hex[:8]}"
                in_flight_at_start = start_client_request(request_id, started)
                render_elapsed = None
                image_count = None
                rendered_ids = None
                rendered_ids_sha256 = None
                try:
                    render_started = time.monotonic()
                    render_request = _post_json(base_url + "/v1/chat/completions/render",
                                                build_render_payload(prompt_messages, target,
                                                                     row.get("sample_temperature", 0.7)),
                                                max(0.1, min(60.0, deadline - time.monotonic())))
                    render_elapsed = time.monotonic() - render_started
                    rendered_ids = render_request.get("token_ids")
                    rendered_ids_sha256 = _token_ids_sha256(rendered_ids)
                    if time.monotonic() >= deadline:
                        rec = {"request_id": request_id, "worker": worker_id,
                                "task_id": row.get("task_id"), "turn": target.get("turn", count),
                                "target_completion_tokens": target["completion_tokens"],
                                "render_elapsed_s": render_elapsed, "render_prompt_tokens": len(rendered_ids or []),
                                "render_prompt_sha256": rendered_ids_sha256,
                                "return_prompt_token_ids": bool(return_prompt_token_ids),
                                "completion_tokens": 0, "output_ids": [], "partial": True,
                                "intentional_boundary_cutoff": True, "error": None}
                        record_client_request(rec, request_id, started, in_flight_at_start)
                        return
                    if not isinstance(rendered_ids, list) or len(rendered_ids) + int(target["completion_tokens"]) > CONTEXT_CAP - 512:
                        raise ValueError("rendered prompt plus target exceeds the 100,000-token cap with 512-token reserve")
                    payload, image_count = build_payload(rendered_ids, prompt_messages, target,
                                                         row.get("sample_temperature", 0.7), request_id,
                                                         return_prompt_token_ids)
                    payload["stream"] = True
                    result = _stream_generate(base_url, payload, deadline, active, lock)
                    meta = result.get("meta_info") or {}
                    actual_prompt_ids = result.get("prompt_token_ids")
                    prompt_ids_exact = (actual_prompt_ids == rendered_ids) if actual_prompt_ids is not None else None
                    prompt_tokens = meta.get("prompt_tokens")
                    output_ids = result["output_ids"]
                    output_tokens = len(output_ids)
                    intentional_cutoff = result["intentional_boundary_cutoff"]
                    rec = {
                        "request_id": meta.get("id", request_id), "worker": worker_id,
                        "task_id": row.get("task_id"), "turn": target.get("turn", count),
                        "target_completion_tokens": target["completion_tokens"],
                        "temperature": row.get("sample_temperature", 0.7),
                        "prompt_tokens": prompt_tokens, "completion_tokens": output_tokens,
                        "cached_tokens": meta.get("cached_tokens"),
                        "cached_tokens_details": meta.get("cached_tokens_details"),
                        "finish_reason": meta.get("finish_reason"),
                        "spec_accept_length": meta.get("spec_accept_length"),
                        "spec_accept_rate": meta.get("spec_accept_rate"),
                        "spec_correct_drafts": meta.get("spec_num_correct_drafts"),
                        "spec_proposed_drafts": meta.get("spec_num_proposed_drafts"),
                        "spec_verify_ct": meta.get("spec_verify_ct"),
                        "server_queue_time_s": meta.get("queue_time"),
                        "server_e2e_latency_s": meta.get("e2e_latency"),
                        "render_elapsed_s": render_elapsed, "image_count": image_count,
                        "render_prompt_tokens": len(rendered_ids),
                        "render_prompt_sha256": rendered_ids_sha256,
                        "return_prompt_token_ids": bool(return_prompt_token_ids),
                        "native_prompt_ids_exact": prompt_ids_exact,
                        "text_prefix": result["text"][:1000], "text_suffix": result["text"][-1000:],
                        "output_ids": output_ids, "elapsed_s": time.monotonic() - started,
                        "error": None, "partial": not result["finished"],
                        "intentional_boundary_cutoff": intentional_cutoff,
                    }
                    forward_at = meta.get("forward_entry_time")
                    prefill_at = meta.get("prefill_finished_time")
                    finish_at = meta.get("request_finished_ts")
                    if all(isinstance(v,(int,float)) for v in (forward_at,prefill_at)):
                        rec["server_prefill_elapsed_s"] = max(0.0,prefill_at-forward_at)
                    if all(isinstance(v,(int,float)) for v in (forward_at,finish_at)):
                        rec["server_inference_elapsed_s"] = max(0.0,finish_at-forward_at)
                    if prompt_ids_exact is False or (return_prompt_token_ids and result["finished"] and prompt_ids_exact is not True):
                        rec["error"] = "native prompt_token_ids differ from render route token_ids"
                        rec["partial"] = not result["finished"]
                    if rec["error"]:
                        with lock:
                            errors.append({"worker": worker_id, "task_id": row.get("task_id"), "turn": count, "error": str(rec["error"])[:300]})
                    record_client_request(rec, request_id, started, in_flight_at_start)
                    if rec["error"]:
                        return
                    if intentional_cutoff or not result["finished"]:
                        return
                except Exception as exc:
                    if time.monotonic() >= deadline:
                        rec = {"request_id": request_id, "worker": worker_id,
                                "task_id": row.get("task_id"), "turn": target.get("turn", count),
                                "target_completion_tokens": target.get("completion_tokens"),
                                "render_elapsed_s": render_elapsed, "render_prompt_tokens": len(rendered_ids or []),
                                "render_prompt_sha256": rendered_ids_sha256,
                                "return_prompt_token_ids": bool(return_prompt_token_ids),
                                "completion_tokens": 0, "output_ids": [], "partial": True,
                                "intentional_boundary_cutoff": True, "error": None}
                        record_client_request(rec, request_id, started, in_flight_at_start)
                        return
                    with lock:
                        errors.append({"worker": worker_id, "task_id": row.get("task_id"), "turn": count,
                                       "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
                    rec = {"request_id": request_id, "worker": worker_id, "task_id": row.get("task_id"),
                                        "turn": count, "target_completion_tokens": target.get("completion_tokens"),
                                        "elapsed_s": time.monotonic() - started, "partial": False,
                                        "render_prompt_tokens": len(rendered_ids or []),
                                        "render_prompt_sha256": rendered_ids_sha256,
                                        "return_prompt_token_ids": bool(return_prompt_token_ids),
                                        "error": f"{type(exc).__name__}: {str(exc)[:240]}"}
                    record_client_request(rec, request_id, started, in_flight_at_start)
                    return
            item += workers

    monitor_thread = threading.Thread(target=monitor, name="sglang-metrics", daemon=True)
    monitor_thread.start()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, i) for i in range(workers)]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append({"stage": "worker", "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
    stop.set()
    monitor_thread.join(timeout=15)
    after = boundary.get("metrics")
    if after is None:
        try:
            after = _metric_snapshot(base_url)
        except Exception as exc:
            after = None
            errors.append({"stage": "boundary_metrics", "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    elapsed = time.monotonic() - begin
    window_elapsed = max(1e-9, min(float(seconds), max(0.0, float(boundary.get("elapsed_s", elapsed)))))
    prompt_sum = sum((r.get("prompt_tokens") or r.get("render_prompt_tokens") or 0) for r in records)
    completion_sum = sum((r.get("completion_tokens") or 0) for r in records)
    # Prefer server counters for complete-window rates. Per-request usage may be absent in some SGLang builds.
    def counter_delta(key):
        if before is None or after is None:
            return None
        a, b = before.get(key, []), after.get(key, [])
        if isinstance(a, dict) or isinstance(b, dict):
            delta = _map_delta(a, b)
            return sum(delta.values()) if delta is not None else None
        if not a or not b or len(a) != len(b):
            return None
        return sum(max(0.0, y - x) for x, y in zip(a, b))
    generated_delta = counter_delta("realtime_decode_tokens_total")
    prefill_compute_delta = counter_delta("realtime_prefill_compute_tokens_total")
    prefill_cache_delta = counter_delta("realtime_prefill_cache_tokens_total")
    completed_generation_delta = counter_delta("generation_tokens_total")
    prompt_delta = counter_delta("prompt_tokens_total")
    cached_delta = counter_delta("cached_tokens_total")
    retracted_delta = counter_delta("retracted_requests")
    if (retracted_delta is None and before is not None and after is not None
            and not before.get("retracted_requests") and not after.get("retracted_requests")):
        # This exact collector creates a labeled series only on first retraction.
        retracted_delta = 0.0
    evicted_delta = counter_delta("evicted_tokens")
    queue_hist = _histogram_delta(before, after, "queue_time_sum", "queue_time_count")
    if queue_hist:
        queue_sum = sum(item["sum_seconds_delta"] for item in queue_hist.values())
        queue_count = sum(item["count_delta"] for item in queue_hist.values())
        queue_summary = {"sum_seconds_delta": queue_sum, "count_delta": queue_count,
                         "mean_seconds": queue_sum / queue_count if queue_count > 0 else None}
    else:
        queue_summary = None
    stage_latency = _histogram_delta(before, after, "stage_latency_sum", "stage_latency_count")
    spec_correct_drafts = sum(int(r.get("spec_correct_drafts") or 0) for r in records)
    spec_proposed_drafts = sum(int(r.get("spec_proposed_drafts") or 0) for r in records)
    result = {
        "schema": "sglang.sglang_replay.v1",
        "status": "completed" if elapsed >= seconds and not errors else ("failed" if errors else "incomplete"),
        "base_url": base_url, "workers": workers, "requested_seconds": seconds, "elapsed_s": elapsed,
        "return_prompt_token_ids": bool(return_prompt_token_ids),
        "client_in_flight_request_peak": client_request_peak,
        "concurrency_semantics": "Client HTTP request lifecycle from render start through native generation end; separate from SGLang running requests and GPU batch membership.",
        "context_limit_tokens": CONTEXT_CAP,
        "corpus_source": corpus_source, "cache_reset": reset_receipt,
        "before_metrics_start_monotonic": start_metrics_at,
        "before": before, "after": after, "samples": samples,
        "generation_tok_s": generated_delta / window_elapsed if generated_delta is not None else completion_sum / window_elapsed,
        "generation_tokens_realtime_counter_delta": generated_delta,
        "generation_tokens_completed_request_counter_delta": completed_generation_delta,
        "generation_tok_s_client_ledger": completion_sum / window_elapsed,
        "prefill_tok_s": (prefill_compute_delta / window_elapsed if prefill_compute_delta is not None else
                          ((prompt_delta - cached_delta) / window_elapsed
                           if prompt_delta is not None and cached_delta is not None else None)),
        "prefill_compute_tokens_realtime_counter_delta": prefill_compute_delta,
        "prefill_cache_tokens_realtime_counter_delta": prefill_cache_delta,
        "prompt_tokens_observed": prompt_sum, "completion_tokens_observed": completion_sum,
        "cached_tokens_delta": cached_delta, "turn_records": records, "errors": errors,
        "cached_tokens_device_delta": counter_delta("cached_tokens_device_total"),
        "cached_tokens_host_delta": counter_delta("cached_tokens_host_total"),
        "effective_device_hit_tokens_delta": counter_delta("effective_device_hit_tokens_total"),
        "effective_host_hit_tokens_delta": counter_delta("effective_host_hit_tokens_total"),
        "preemptions_retracted_requests_delta": retracted_delta,
        "retraction_counter_lazy_zero_supported": before is not None and after is not None,
        "queue_time_seconds_delta": queue_summary,
        "per_stage_req_latency_seconds_delta": stage_latency,
        "evicted_tokens_delta": evicted_delta,
        "spec_verify_calls_delta": counter_delta("spec_verify_calls_total"),
        "spec_correct_drafts_observed": spec_correct_drafts,
        "spec_proposed_drafts_observed": spec_proposed_drafts,
        "spec_draft_acceptance_rate_observed": (spec_correct_drafts / spec_proposed_drafts
                                                 if spec_proposed_drafts else None),
        "spec_accept_length_boundary": _gauge_max(after.get("spec_accept_length", [])) if after else None,
        "spec_draft_tokens_boundary": _gauge_max(after.get("spec_num_draft_tokens", [])) if after else None,
        "host_mamba_used_tokens_boundary": _gauge_max(after.get("host_mamba_used_tokens", [])) if after else None,
        "host_mamba_total_tokens_boundary": _gauge_max(after.get("host_mamba_total_tokens", [])) if after else None,
        "host_cache_used_tokens_boundary": _gauge_max(after.get("host_cached_tokens", [])) if after else None,
        "host_cache_total_tokens_boundary": _gauge_max(after.get("host_cache_total_tokens", [])) if after else None,
        "limitations": ["Each turn renders through the installed chat and image path before native /generate.",
                        "Native prompt identity is checked only when return_prompt_token_ids is enabled; render token count and SHA-256 are recorded in both modes.",
                        "Live decode and prefill rates use scheduler counters; completed-request counters omit partial requests.",
                        "Metric names vary by SGLang build. Host Mamba gauges may be absent in this SGLang source.",
                        "SGLang creates labeled retraction counter series on first increment; an absent baseline series is zero.",
                        "Client request times are relative to arm start and include render plus generation. This interface does not expose exact GPU batch membership; retain server logs for batch-level review.",
                        "The SGLang source has no speculative accepted-token counter; it exposes a mean acceptance gauge and verification counter."],
    }
    path = outdir / f"replay_sglang_{workers}_{int(time.time())}.json"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    result["result_path"] = str(path)
    line = {key: value for key, value in result.items() if key not in ("turn_records", "samples", "before", "after")}
    line.update(turn_records=len(records), sample_count=len(samples), error_count=len(errors))
    print("SGLANG_REPLAY " + json.dumps(line, sort_keys=True, separators=(",", ":")), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=DEFAULT_SECONDS)
    parser.add_argument("--sample-interval-s", type=float, default=10.0)
    parser.add_argument("--no-return-prompt-token-ids", dest="return_prompt_token_ids",
                        action="store_false", default=True,
                        help="omit the full prompt ID list from each native stream event")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()
    run_replay(args.base_url, args.corpus, args.workers, args.seconds, args.outdir,
               args.sample_interval_s, args.return_prompt_token_ids)


if __name__ == "__main__":
    main()
