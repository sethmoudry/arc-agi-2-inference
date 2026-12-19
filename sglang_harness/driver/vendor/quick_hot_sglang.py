#!/usr/bin/env python3
"""Short hot-prefix SGLang replay for sglang concurrency checks."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import pathlib
import sys
import threading
import time
import uuid


_REPLAY_PATH = pathlib.Path(__file__).with_name("replay_sglang.py")
_SPEC = importlib.util.spec_from_file_location("sglang_quick_hot_replay_helpers", _REPLAY_PATH)
_REPLAY = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _REPLAY
_SPEC.loader.exec_module(_REPLAY)


def _sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def build_hot_payload(case, max_new_tokens, request_id):
    """Build the native payload from the exact prepared render IDs."""
    target = dict(case["target"])
    target["completion_tokens"] = int(max_new_tokens)
    payload, image_count = _REPLAY.build_payload(
        case["rendered_ids"], case["messages"], target, case["temperature"],
        request_id=request_id, return_prompt_token_ids=False,
    )
    if case.get("cache_salt") is not None:
        payload["cache_salt"] = case["cache_salt"]
    payload["stream"] = True
    return payload, image_count


def attach_host_preloads(cases, receipt_path):
    """Attach a host-preload salt only when the rendered token IDs match."""
    receipt = json.loads(pathlib.Path(receipt_path).read_text())
    if receipt.get("schema") != "sglang.shared_host_preloads.v1":
        raise ValueError("shared host-preload receipt has an unknown schema")
    rows = receipt.get("preloads")
    if not isinstance(rows, list):
        raise ValueError("shared host-preload receipt has no preload list")
    by_sha = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("shared host-preload row is invalid")
        digest, salt = row.get("prompt_ids_sha256"), row.get("cache_salt")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                or not isinstance(salt, str) or not salt):
            raise ValueError("shared host-preload row has invalid ID hash or salt")
        by_sha[digest] = salt
    matched = 0
    for case in cases:
        salt = by_sha.get(_sha_ids(case["rendered_ids"]))
        if salt is not None:
            case["cache_salt"] = salt
            matched += 1
    return {"receipt_path": str(receipt_path), "receipt_sha256": hashlib.sha256(
                pathlib.Path(receipt_path).read_bytes()).hexdigest(),
            "preload_rows": len(rows), "matched_cases": matched}


def _read_prepared(path, corpus_sha):
    path = pathlib.Path(path)
    if not path.is_file():
        return None
    obj = json.loads(path.read_text())
    if obj.get("schema") != "sglang.quick_hot_prepared.v1" or obj.get("corpus_sha256") != corpus_sha:
        raise ValueError(f"prepared hot cases do not match corpus: {path}")
    return obj


def prepare_warmcases(base_url, corpus_path, prepared_path, count=32,
                      min_prompt_tokens=20_000, max_prompt_tokens=60_000):
    """Render and save the first eligible real histories for later profile reuse."""
    corpus, source = _REPLAY._read_corpus(corpus_path)
    cached = _read_prepared(prepared_path, source["sha256"])
    if cached is not None:
        if len(cached.get("cases", [])) < count:
            raise ValueError("prepared hot-case file has too few cases")
        return cached

    cases, errors = [], []
    base_url = base_url.rstrip("/")
    for row_index, row in enumerate(corpus):
        messages = row["final_request_messages"]
        targets = row["generation_targets"]
        user_turns = [m for m in messages if m.get("role") == "user"]
        if not user_turns or len(targets) < len(user_turns):
            errors.append({"row": row_index, "task_id": row.get("task_id"), "error": "missing final turn target"})
            continue
        target = dict(targets[len(user_turns) - 1])
        try:
            rendered = _REPLAY._post_json(
                base_url + "/v1/chat/completions/render",
                _REPLAY.build_render_payload(messages, target, row.get("sample_temperature", 0.7)),
                timeout=180,
            )
            ids = rendered.get("token_ids")
            if not isinstance(ids, list) or not ids or any(type(t) is not int for t in ids):
                raise ValueError("render route returned invalid token IDs")
            if len(ids) < min_prompt_tokens or len(ids) > max_prompt_tokens:
                continue
            images = _REPLAY.images_from_messages(messages)
            compact, image_count = _REPLAY.compact_image_ids(ids)
            if image_count != len(images):
                raise ValueError("rendered image spans do not match history images")
            cases.append({
                "case_index": len(cases), "corpus_row": row_index,
                "task_id": row.get("task_id"), "turn": target.get("turn"),
                "messages": messages, "target": target,
                "temperature": float(row.get("sample_temperature", 0.7)),
                "rendered_ids": ids, "compact_prompt_ids": compact,
                "prompt_tokens": len(ids), "prompt_sha256": _sha_ids(ids),
                "image_count": image_count, "images": images,
            })
        except Exception as exc:
            errors.append({"row": row_index, "task_id": row.get("task_id"),
                           "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        if len(cases) >= count:
            break
    if len(cases) < count:
        raise RuntimeError(
            f"found {len(cases)} eligible histories; need {count} in "
            f"{min_prompt_tokens}..{max_prompt_tokens} rendered tokens; errors={errors[:5]}"
        )
    obj = {
        "schema": "sglang.quick_hot_prepared.v1", "corpus_source": source,
        "corpus_sha256": source["sha256"], "renderer_route": "/v1/chat/completions/render",
        "model": "flashnext", "temperature": "per corpus row", "reasoning_effort": "xhigh",
        "min_prompt_tokens": min_prompt_tokens, "max_prompt_tokens": max_prompt_tokens,
        "cases": cases[:count], "selection_errors": errors,
    }
    path = pathlib.Path(prepared_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")) + "\n")
    return obj


def _sum_map_delta(before, after):
    delta = _REPLAY._map_delta(before, after)
    return sum(delta.values()) if delta is not None else None


def _counter_delta(before, after, key):
    if before is None or after is None:
        return None
    a, b = before.get(key), after.get(key)
    if isinstance(a, dict) or isinstance(b, dict):
        return _sum_map_delta(a or {}, b or {})
    if not a or not b or len(a) != len(b):
        return None
    return sum(max(0.0, y - x) for x, y in zip(a, b))


def _gauge_summary(snapshots, key):
    values = [float(v) for row in snapshots for v in row.get(key, []) if isinstance(v, (int, float))]
    return {"mean": sum(values) / len(values), "peak": max(values), "samples": len(values)} if values else None


def _latency_mean(records, key):
    values = [float(r[key]) for r in records if isinstance(r.get(key), (int, float))]
    return {"mean_seconds": sum(values) / len(values), "count": len(values)} if values else {"mean_seconds": None, "count": 0}


def _cache_hit_counters(state):
    detail = (state.get("meta_info") or {}).get("cached_tokens_details")
    host = detail.get("host") if isinstance(detail, dict) else None
    device = None
    if isinstance(detail, dict):
        device = detail.get("device", detail.get("gpu"))
    if type(host) is not int or host < 0:
        host = None
    if type(device) is not int or device < 0:
        device = None
    total = (state.get("meta_info") or {}).get("cached_tokens")
    if type(total) is not int or total < 0:
        total = (host + device) if host is not None and device is not None else None
    return {"cached_tokens": total, "host_cached_tokens": host,
            "device_cached_tokens": device}


def _reused_preload_error(case, state):
    if case.get("cache_salt") is None:
        return None
    if (_cache_hit_counters(state)["cached_tokens"] or 0) <= 0:
        return "reused preload did not report positive native cached tokens"
    return None


def _run_warmup_batches(cases, workers, warm_one, admission_step):
    """Run preloads in batches. Stop before the next batch after any failure."""
    step = workers if admission_step is None else int(admission_step)
    if step < 1 or step > workers:
        raise ValueError("warm admission step must be between 1 and workers")
    records, errors, batch_sizes = [], [], []
    active = 0
    peak_active = 0
    active_lock = threading.Lock()

    def run_one(index, case):
        nonlocal active, peak_active
        with active_lock:
            active += 1
            peak_active = max(peak_active, active)
        try:
            return warm_one(index, case)
        finally:
            with active_lock:
                active -= 1

    for start in range(0, workers, step):
        batch = list(enumerate(cases[start:start + step], start=start))
        batch_sizes.append(len(batch))
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = {pool.submit(run_one, i, case): i for i, case in batch}
            batch_errors = []
            for future in concurrent.futures.as_completed(futures):
                try:
                    row = future.result()
                    records.append(row)
                    if row.get("error") or not row.get("finished"):
                        batch_errors.append(row)
                except Exception as exc:
                    failure = {"case_index": futures[future],
                               "error": f"{type(exc).__name__}: {str(exc)[:220]}"}
                    errors.append(failure)
                    batch_errors.append(failure)
            errors.extend(row for row in batch_errors if row not in errors)
        if batch_errors:
            break
    return records, errors, {
        "requested_step_size": admission_step,
        "effective_step_size": step,
        "actual_batch_sizes": batch_sizes,
        "requests_admitted": sum(batch_sizes),
        "max_concurrent_requests": peak_active,
    }


def run_quick(base_url, corpus_path, workers, seconds=120, out="results/quick_hot",
              preparedpath="results/quick_hot/prepared_warmcases.json",
              sample_interval=5.0, output_tokens=512, warm_timeout=300,
              warm_admission_step=None, reuse_host_preloads=None):
    """Prewarm N real long histories, then sustain N hot decode requests."""
    if workers not in (24, 32):
        raise ValueError("quick hot replay supports 24 or 32 workers")
    if seconds <= 0 or sample_interval <= 0 or output_tokens < 256:
        raise ValueError("seconds/sample interval must be positive and output_tokens at least 256")
    if warm_admission_step is not None and not 1 <= int(warm_admission_step) <= workers:
        raise ValueError("warm admission step must be between 1 and workers")
    prepared = prepare_warmcases(base_url, corpus_path, preparedpath, count=32)
    cases = [dict(case) for case in prepared["cases"][:workers]]
    preload_reuse = None
    if reuse_host_preloads is not None:
        preload_reuse = attach_host_preloads(cases, reuse_host_preloads)
    base_url = base_url.rstrip("/")
    warm_before = _REPLAY._metric_snapshot(base_url)
    warm_started = time.monotonic()
    warm_records, warm_errors = [], []

    def warm_one(i, case):
        rid = f"sglang-hot-warm-{workers}-{i}-{uuid.uuid4().hex[:10]}"
        payload, image_count = build_hot_payload(case, 1, rid)
        result = _REPLAY._stream_generate(base_url, payload, time.monotonic() + warm_timeout,
                                          {}, threading.Lock())
        hit_counters = _cache_hit_counters(result)
        error = None if result["finished"] else "warmup did not finish"
        reuse_error = _reused_preload_error(case, result)
        if reuse_error is not None:
            error = reuse_error
        return {"request_id": rid, "case_index": i, "task_id": case["task_id"],
                "prompt_tokens": case["prompt_tokens"], "prompt_sha256": case["prompt_sha256"],
                "cache_salt": case.get("cache_salt"),
                "cached_tokens_details": (result.get("meta_info") or {}).get("cached_tokens_details"),
                **hit_counters,
                "image_count": image_count, "completion_tokens": len(result["output_ids"]),
                "finished": result["finished"], "error": error}

    warm_records, warm_errors, warm_admission = _run_warmup_batches(
        cases, workers, warm_one, warm_admission_step)
    warm_elapsed = time.monotonic() - warm_started
    try:
        warm_after = _REPLAY._metric_snapshot(base_url)
    except Exception as exc:
        warm_after = None
        warm_errors.append({"stage": "warmup_after_metrics",
                            "error": f"{type(exc).__name__}: {str(exc)[:220]}"})
    pathlib.Path(out).mkdir(parents=True,exist_ok=True)
    (pathlib.Path(out)/'warmup.json').write_text(json.dumps({
        'records':warm_records,'errors':warm_errors,'elapsed_s':warm_elapsed,
        'before_metrics':warm_before,'after_metrics':warm_after,
        'requested_workers':workers,'admission':warm_admission},indent=2)+'\n')
    if warm_errors:
        raise RuntimeError(f"hot prefix warmup failed: {warm_errors[:3]}")

    before = _REPLAY._metric_snapshot(base_url)
    begin = time.monotonic()
    deadline = begin + seconds
    lock = threading.Lock()
    active = {}
    client_active = {}
    records, errors, samples = [], [], []
    peak_active = 0
    boundary = {}
    stop = threading.Event()

    def monitor():
        while not stop.wait(min(sample_interval, max(0.01, deadline - time.monotonic()))):
            stamp = time.monotonic()
            if stamp >= deadline:
                break
            try:
                snap = _REPLAY._metric_snapshot(base_url)
                with lock:
                    samples.append({"elapsed_s": stamp - begin, **snap})
            except Exception as exc:
                with lock:
                    errors.append({"stage": "metrics", "error": f"{type(exc).__name__}: {str(exc)[:180]}"})
        try:
            snap = _REPLAY._metric_snapshot(base_url)
            boundary.update(metrics=snap, elapsed_s=time.monotonic() - begin)
            with lock:
                samples.append({"elapsed_s": time.monotonic() - begin, **snap})
                outstanding = list(active.items())
                for _, conn in outstanding:
                    try:
                        if conn.sock:
                            conn.sock.shutdown(_REPLAY.socket.SHUT_RDWR)
                    except OSError:
                        pass
            boundary["abort_requests"] = [
                {"rid": rid, "result": _REPLAY._abort_request(base_url, rid)} for rid, _ in outstanding
            ]
        except Exception as exc:
            errors.append({"stage": "boundary_metrics", "error": f"{type(exc).__name__}: {str(exc)[:180]}"})

    def worker(i, case):
        nonlocal peak_active
        while time.monotonic() < deadline:
            rid = f"sglang-hot-{workers}-{i}-{uuid.uuid4().hex}"
            payload, image_count = build_hot_payload(case, output_tokens, rid)
            started = time.monotonic()
            with lock:
                client_active[rid] = started
                peak_active = max(peak_active, len(client_active))
                in_flight_at_start = len(client_active)
            try:
                state = _REPLAY._stream_generate(base_url, payload, deadline, active, lock)
                ended = time.monotonic()
                with lock:
                    client_active.pop(rid, None)
                    records.append({
                        "request_id": rid, "worker": i, "case_index": case["case_index"],
                        "task_id": case["task_id"], "prompt_tokens": case["prompt_tokens"],
                        "prompt_sha256": case["prompt_sha256"],
                        "cache_salt": case.get("cache_salt"), "image_count": image_count,
                        "cached_tokens_details": (state.get("meta_info") or {}).get("cached_tokens_details"),
                        **_cache_hit_counters(state),
                        "return_prompt_token_ids": False, "target_completion_tokens": output_tokens,
                        "completion_tokens": len(state["output_ids"]), "output_ids": state["output_ids"],
                        "finish_reason": (state.get("meta_info") or {}).get("finish_reason"),
                        "cached_tokens": (state.get("meta_info") or {}).get("cached_tokens"),
                        "server_queue_time_s": (state.get("meta_info") or {}).get("queue_time"),
                        "server_e2e_latency_s": (state.get("meta_info") or {}).get("e2e_latency"),
                        "server_text_prefix": state.get("text", "")[:300],
                        "start_s": started - begin, "end_s": ended - begin,
                        "client_in_flight_at_start": in_flight_at_start,
                        "elapsed_s": ended - started, "partial": not state["finished"],
                        "intentional_boundary_cutoff": state["intentional_boundary_cutoff"], "error": None,
                    })
                if state["intentional_boundary_cutoff"] or not state["finished"]:
                    return
            except Exception as exc:
                if time.monotonic() >= deadline:
                    with lock:
                        client_active.pop(rid, None)
                    return
                with lock:
                    client_active.pop(rid, None)
                    errors.append({"worker": i, "case_index": case["case_index"],
                                   "request_id": rid, "error": f"{type(exc).__name__}: {str(exc)[:220]}"})
                    records.append({"request_id": rid, "worker": i, "case_index": case["case_index"],
                                    "task_id": case["task_id"], "prompt_tokens": case["prompt_tokens"],
                                    "prompt_sha256": case["prompt_sha256"], "target_completion_tokens": output_tokens,
                                    "start_s": started - begin, "end_s": time.monotonic() - begin,
                                    "error": f"{type(exc).__name__}: {str(exc)[:220]}"})
                return

    monitor_thread = threading.Thread(target=monitor, name="sglang-quick-hot-metrics", daemon=True)
    monitor_thread.start()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, i, cases[i]) for i in range(workers)]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append({"stage": "worker", "error": f"{type(exc).__name__}: {str(exc)[:220]}"})
    stop.set()
    monitor_thread.join(timeout=15)
    after = boundary.get("metrics")
    if after is None:
        try:
            after = _REPLAY._metric_snapshot(base_url)
        except Exception as exc:
            errors.append({"stage": "after_metrics",
                           "error": f"{type(exc).__name__}: {str(exc)[:220]}"})
        boundary["metrics"] = after
    elapsed = max(1e-9, float(boundary.get("elapsed_s", min(seconds, time.monotonic() - begin))))
    generated = _counter_delta(before, after, "realtime_decode_tokens_total")
    prefill_compute = _counter_delta(before, after, "realtime_prefill_compute_tokens_total")
    prefill_cache = _counter_delta(before, after, "realtime_prefill_cache_tokens_total")
    host_hits = _counter_delta(before, after, "effective_host_hit_tokens_total")
    host_cached = _counter_delta(before, after, "cached_tokens_host_total")
    ledger_tokens = sum(int(r.get("completion_tokens") or 0) for r in records)
    snapshots = samples + ([{"elapsed_s": elapsed, **after}] if after else [])
    result = {
        "schema": "sglang.quick_hot_sglang.v1", "status": "completed" if elapsed >= seconds and not errors else ("failed" if errors else "incomplete"),
        "base_url": base_url, "workers": workers, "requested_seconds": seconds,
        "elapsed_s": elapsed, "output_tokens": output_tokens,
        "return_prompt_token_ids": False, "prepared_path": str(preparedpath),
        "host_preload_reuse": preload_reuse,
        "prepared_sha256": hashlib.sha256(pathlib.Path(preparedpath).read_bytes()).hexdigest(),
        "corpus_source": prepared["corpus_source"],
        "warmup": {"requested_histories": workers,
                   "completed_histories": sum(bool(row.get("finished")) and not row.get("error")
                                               for row in warm_records),
                   "elapsed_s": warm_elapsed, "before_metrics": warm_before, "after_metrics": warm_after,
                   "records": warm_records, "errors": warm_errors,
                   "admission": warm_admission},
        "metrics": {
            "generation_tokens_delta": generated,
            "generation_tok_s": generated / elapsed if generated is not None else None,
            "client_ledger_generation_tokens": ledger_tokens,
            "client_ledger_generation_tok_s": ledger_tokens / elapsed,
            "prefill_compute_tokens_delta": prefill_compute,
            "prefill_compute_tok_s": prefill_compute / elapsed if prefill_compute is not None else None,
            "prefill_cache_tokens_delta": prefill_cache,
            "prefill_cache_tok_s": prefill_cache / elapsed if prefill_cache is not None else None,
            "host_hit_tokens_delta": host_hits, "host_cached_tokens_delta": host_cached,
            "kv_used_tokens": _gauge_summary(snapshots, "kv_used_tokens"),
            "kv_evictable_tokens": _gauge_summary(snapshots, "kv_evictable_tokens"),
            "running": _gauge_summary(snapshots, "running"),
            "waiting": _gauge_summary(snapshots, "waiting"),
            "generation_throughput_gauge": _gauge_summary(snapshots, "generation_tok_s"),
        },
        "latency": {key: _latency_mean(records, key) for key in ("server_queue_time_s", "server_e2e_latency_s")},
        "client_in_flight_request_peak": peak_active,
        "turn_records": records, "metric_samples": samples, "boundary": boundary, "errors": errors,
    }
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"quick_hot_{workers}_{int(time.time())}.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["result_path"] = str(path)
    print("SGLANG_QUICK_HOT " + json.dumps({
        'status':result['status'],'workers':workers,'seconds':elapsed,
        'metrics':result['metrics'],'errors':len(errors)},sort_keys=True),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--workers", type=int, choices=(24, 32), required=True)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--out", default="results/quick_hot")
    parser.add_argument("--prepared", default="results/quick_hot/prepared_warmcases.json")
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--warm-admission-step", type=int, default=None,
                        help="preload this many histories at a time; default admits all workers together")
    parser.add_argument("--reuse-host-preloads", default=None,
                        help="reuse exact-match salts from a shared host-churn receipt")
    args = parser.parse_args()
    run_quick(args.endpoint, args.corpus, args.workers, args.seconds, args.out,
              args.prepared, output_tokens=args.output_tokens,
              warm_admission_step=args.warm_admission_step,
              reuse_host_preloads=args.reuse_host_preloads)


if __name__ == "__main__":
    main()
