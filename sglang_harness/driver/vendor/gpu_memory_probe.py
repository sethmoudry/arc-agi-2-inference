#!/usr/bin/env python3
"""Measure GPU memory during native SGLang requests on prepared ARC cases.

This client does not start, stop, or configure the SGLang server. It drains and
flushes the server between independent measurements, then records device-wide
memory readings from one persistent nvidia-smi loop process.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import pathlib
import queue
import subprocess
import sys
import threading
import time
import uuid
import urllib.error
import urllib.request


HERE = pathlib.Path(__file__).resolve().parent
REPLAY_PATH = HERE / "replay_sglang.py"
_SPEC = importlib.util.spec_from_file_location(
    "sglang_gpu_memory_replay_helpers", REPLAY_PATH
)
_REPLAY = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _REPLAY
_SPEC.loader.exec_module(_REPLAY)

SUPPORTED_SCHEMAS = {"sglang-prepared-v1", "sglang.quick_hot_prepared.v1"}


def parse_nvidia_smi_row(line: str):
    """Parse one no-header CSV row: index, used MiB, free MiB, total MiB."""
    fields = [part.strip() for part in line.strip().split(",")]
    if len(fields) != 4:
        return None
    try:
        index, used, free, total = (int(value) for value in fields)
    except ValueError:
        return None
    if min(index, used, free, total) < 0 or used + free > total + 32:
        return None
    return {"gpu_index": index, "used_mib": used, "free_mib": free, "total_mib": total}


def summarize_gpu_window(samples, start_time, end_time):
    """Summarize per-GPU usage in a monotonic time window."""
    before = {}
    inside = {}
    for sample in samples:
        idx = sample["gpu_index"]
        if sample["time"] < start_time:
            if idx not in before or sample["time"] > before[idx]["time"]:
                before[idx] = sample
        elif sample["time"] <= end_time:
            inside.setdefault(idx, []).append(sample)
    result = {}
    for idx, rows in sorted(inside.items()):
        if idx not in before:
            raise RuntimeError(f"missing pre-measurement baseline for GPU {idx}")
        baseline = before[idx]
        peak_used = max(row["used_mib"] for row in rows)
        min_free = min(row["free_mib"] for row in rows)
        result[str(idx)] = {
            "baseline_used_mib": baseline["used_mib"],
            "minimum_free_mib": min_free,
            "peak_used_mib": peak_used,
            "peak_delta_used_mib": peak_used - baseline["used_mib"],
            "total_mib": max(row["total_mib"] for row in rows),
            "samples": len(rows),
        }
    if not result:
        raise RuntimeError("nvidia-smi returned no samples during the measurement")
    return result


def _case_id(case, index):
    return str(case.get("id", case.get("task_id", case.get("case_id", index))))


def select_cases(document, *, case_ids=None, image_counts=None, limit=None):
    """Select prepared cases by ID or image count, preserving file order."""
    if document.get("schema") not in SUPPORTED_SCHEMAS:
        raise ValueError(f"unsupported prepared schema: {document.get('schema')!r}")
    cases = document.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("prepared file must contain a non-empty cases list")
    wanted_ids = set(case_ids or [])
    wanted_counts = set(image_counts or [])
    selected = []
    for index, case in enumerate(cases):
        cid = _case_id(case, index)
        count = case_image_count(case)
        if wanted_ids and cid not in wanted_ids:
            continue
        if wanted_counts and count not in wanted_counts:
            continue
        selected.append((cid, case))
    if wanted_ids:
        found = {cid for cid, _ in selected}
        missing = sorted(wanted_ids - found)
        if missing:
            raise ValueError(f"case IDs not found: {', '.join(missing)}")
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("case selection is empty")
    return selected


def _prompt_ids(case):
    ids = case.get("ids") or case.get("rendered_ids")
    if not isinstance(ids, list) or not ids or any(type(token) is not int for token in ids):
        raise ValueError("prepared case needs integer ids or rendered_ids")
    compact = case.get("compact_prompt_ids")
    if compact is not None:
        if not isinstance(compact, list) or not compact or any(type(token) is not int for token in compact):
            raise ValueError("compact_prompt_ids must be a non-empty integer list")
        compact_ids = compact
        _, found_count = _REPLAY.compact_image_ids(ids)
    else:
        compact_ids, found_count = _REPLAY.compact_image_ids(ids)
    return compact_ids, found_count


def case_image_count(case):
    if isinstance(case.get("image_count"), int):
        return case["image_count"]
    media = case.get("media")
    if media is None:
        media = case.get("images")
    if isinstance(media, list):
        return len(media)
    if isinstance(case.get("ids") or case.get("rendered_ids"), list):
        return _prompt_ids(case)[1]
    raise ValueError("prepared case has no image count or token IDs")


def build_generate_payload(case, max_new_tokens, request_id=None):
    """Build a native /generate request from either supported prepared schema."""
    prompt_ids, token_image_count = _prompt_ids(case)
    media = case.get("media")
    if media is None:
        media = case.get("images")
    if media is None:
        messages = case.get("messages") or []
        media = _REPLAY.images_from_messages(messages)
    if not isinstance(media, list):
        raise ValueError("prepared case media/images must be a list")
    if token_image_count != len(media):
        raise ValueError(
            f"image token count ({token_image_count}) differs from media count ({len(media)})"
        )
    for item in media:
        if not isinstance(item, str) or not item.startswith("data:image/"):
            raise ValueError("prepared media must contain inline image data URLs")
    target = case.get("target") or {}
    seed = target.get("seed", case.get("seed", 502))
    temperature = case.get("temperature", 0.0)
    sampling = {
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_p": 0.95,
        "top_k": 20,
        "sampling_seed": int(seed),
        "ignore_eos": True,
    }
    if sampling["max_new_tokens"] not in (1, 8):
        raise ValueError("max_new_tokens must be 1 or 8")
    payload = {
        "input_ids": prompt_ids,
        "sampling_params": sampling,
        "rid": request_id or uuid.uuid4().hex,
        "stream": False,
        "return_prompt_token_ids": False,
    }
    if media:
        payload["image_data"] = media
    return payload


class GpuMemorySampler:
    """One persistent nvidia-smi process that samples every 50 ms."""

    def __init__(self, executable="nvidia-smi", loop_ms=50):
        if loop_ms != 50:
            raise ValueError("this probe uses a fixed 50 ms sampling interval")
        self.command = [
            executable,
            "--query-gpu=index,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
            "--loop-ms=50",
        ]
        self.samples = []
        self.errors = queue.Queue()
        self._lock = threading.Lock()
        self._proc = None
        self._thread = None

    def start(self):
        self._proc = subprocess.Popen(
            self.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        self._thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with self._lock:
                if self.samples:
                    return
            if self._proc.poll() is not None:
                stderr = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"nvidia-smi exited early: {stderr[-500:]}")
            time.sleep(0.05)
        raise TimeoutError("nvidia-smi produced no GPU readings within 10 seconds")

    def _read_stdout(self):
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            parsed = parse_nvidia_smi_row(line)
            if parsed is None:
                continue
            parsed["time"] = time.monotonic()
            with self._lock:
                self.samples.append(parsed)
        if self._proc.poll() not in (None, 0):
            err = self._proc.stderr.read() if self._proc.stderr else ""
            self.errors.put(err[-500:])

    def snapshot(self):
        with self._lock:
            return list(self.samples)

    def stop(self):
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        if self._thread is not None:
            self._thread.join(timeout=5)


def _post_json(url, payload, timeout):
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        text = exc.read(500).decode("utf-8", "replace")
        raise RuntimeError(f"POST {url} returned HTTP {exc.code}: {text}") from exc


def _request_one(endpoint, payload, timeout, barrier=None):
    if barrier is not None:
        barrier.wait(timeout=timeout)
    start = time.monotonic()
    response = _post_json(endpoint.rstrip("/") + "/generate", payload, timeout)
    return {
        "elapsed_s": time.monotonic() - start,
        "output_tokens": len(response.get("output_ids") or []),
        "text_excerpt": (response.get("text") or "")[:500],
        "cached_tokens": (response.get("meta_info") or {}).get("cached_tokens"),
    }


def run_serial(endpoint, selected, *, max_new_tokens, timeout, drain_timeout, sampler):
    results = []
    for cid, case in selected:
        reset = _REPLAY.drain_and_flush(endpoint, timeout=drain_timeout)
        payload = build_generate_payload(case, max_new_tokens, request_id=f"mem-{cid}-{uuid.uuid4().hex[:8]}")
        start = time.monotonic()
        try:
            response = _request_one(endpoint, payload, timeout)
            error = None
        except Exception as exc:
            response = None
            error = f"{type(exc).__name__}: {str(exc)[:500]}"
        end = time.monotonic()
        results.append({
            "case_id": cid, "image_count": case_image_count(case), "reset": reset,
            "request": response, "error": error,
            "gpu_memory": summarize_gpu_window(sampler.snapshot(), start, end),
        })
    return results


def run_concurrent(endpoint, selected, *, max_new_tokens, timeout, drain_timeout, sampler):
    reset = _REPLAY.drain_and_flush(endpoint, timeout=drain_timeout)
    barrier = threading.Barrier(len(selected))
    payloads = [
        (cid, build_generate_payload(case, max_new_tokens, request_id=f"mem-{cid}-{uuid.uuid4().hex[:8]}"))
        for cid, case in selected
    ]
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(payloads)) as pool:
        futures = {
            pool.submit(_request_one, endpoint, payload, timeout, barrier): cid
            for cid, payload in payloads
        }
        rows = []
        for future in concurrent.futures.as_completed(futures, timeout=timeout + 30):
            cid = futures[future]
            try:
                rows.append({"case_id": cid, "request": future.result(), "error": None})
            except Exception as exc:
                rows.append({"case_id": cid, "request": None, "error": f"{type(exc).__name__}: {str(exc)[:500]}"})
    end = time.monotonic()
    return [{
        "concurrency": len(selected), "case_ids": [cid for cid, _ in selected],
        "image_counts": {cid: case_image_count(case) for cid, case in selected},
        "reset": reset, "elapsed_s": end - start, "requests": sorted(rows, key=lambda row: row["case_id"]),
        "gpu_memory": summarize_gpu_window(sampler.snapshot(), start, end),
    }]


def run(args):
    prepared_path = pathlib.Path(args.prepared)
    document = json.loads(prepared_path.read_text())
    case_ids = args.case_ids.split(",") if args.case_ids else None
    counts = [int(value) for value in args.image_counts.split(",")] if args.image_counts else None
    if args.stage == "case" and not case_ids:
        raise ValueError("case stage requires --case-ids with one ID")
    if args.stage == "top-images" and not counts:
        raise ValueError("top-images stage requires --image-counts")
    selected = select_cases(document, case_ids=case_ids, image_counts=counts)
    if args.stage == "top-images":
        first_by_count = {}
        for cid, case in selected:
            first_by_count.setdefault(case_image_count(case), (cid, case))
        missing = sorted(set(counts) - set(first_by_count))
        if missing:
            raise ValueError(f"no prepared case for image counts: {missing}")
        selected = [first_by_count[count] for count in counts]
    if args.stage == "concurrent" and not case_ids:
        selected = selected[:32]
    if args.stage == "case":
        if len(selected) != 1:
            raise ValueError("case stage requires exactly one selected case ID")
    elif args.stage == "concurrent":
        if len(selected) != 32:
            raise ValueError("concurrent stage requires exactly 32 selected cases")
    sampler = GpuMemorySampler(args.nvidia_smi)
    sampler.start()
    try:
        if args.stage == "concurrent":
            measurements = run_concurrent(
                args.endpoint, selected, max_new_tokens=args.max_new_tokens,
                timeout=args.request_timeout, drain_timeout=args.drain_timeout,
                sampler=sampler,
            )
        else:
            measurements = run_serial(
                args.endpoint, selected, max_new_tokens=args.max_new_tokens,
                timeout=args.request_timeout, drain_timeout=args.drain_timeout,
                sampler=sampler,
            )
    finally:
        sampler.stop()
    doc = {
        "schema": "sglang-gpu-memory-probe.v1", "name": args.name,
        "status": "PASS" if all(
            row.get("error") is None
            and all(request.get("error") is None for request in row.get("requests", []))
            for row in measurements
        ) else "FAIL",
        "stage": args.stage, "prepared_path": str(prepared_path),
        "prepared_schema": document.get("schema"), "endpoint": args.endpoint,
        "max_new_tokens": args.max_new_tokens,
        "memory_source": "device-wide nvidia-smi GPU memory.used/free/total; 50 ms sampling; delta is relative to pre-request device baseline",
        "sampler_command": sampler.command, "measurements": measurements,
    }
    output = pathlib.Path(args.outdir) / f"{args.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "complete", "result": str(output), "measurements": len(measurements)}))
    return doc


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="SGLang server base URL")
    parser.add_argument("--prepared", required=True, help="Prepared case JSON")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--name", required=True, help="Result name; saved as NAME.json")
    parser.add_argument("--stage", required=True, choices=("case", "top-images", "concurrent"))
    parser.add_argument("--case-ids", help="Comma-separated IDs; required for case, optional for other stages")
    parser.add_argument("--image-counts", help="Comma-separated image counts for top-images stage")
    parser.add_argument("--max-new-tokens", type=int, choices=(1, 8), default=1)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--drain-timeout", type=float, default=180)
    parser.add_argument("--nvidia-smi", default="nvidia-smi")
    return parser


if __name__ == "__main__":
    run(make_parser().parse_args())
