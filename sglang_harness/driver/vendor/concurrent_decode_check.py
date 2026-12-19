#!/usr/bin/env python3
"""Prove 32 concurrent short generations reached the native decode graph."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any


_METRIC = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)\{([^}]*)\}\s+([^\s]+)")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"')
_RUNNING = "sglang:num_running_reqs"
_GENERATED = "sglang:generation_tokens_total"


def parse_metrics(text: str) -> dict[str, list[dict[str, Any]]]:
    """Parse only the Prometheus samples needed for this check."""
    result: dict[str, list[dict[str, Any]]] = {_RUNNING: [], _GENERATED: []}
    for line in text.splitlines():
        match = _METRIC.match(line.strip())
        if not match:
            continue
        name, label_text, raw_value = match.groups()
        if name not in result:
            continue
        try:
            value = float(raw_value)
        except ValueError:
            continue
        labels = {key: bytes(value, "utf-8").decode("unicode_escape")
                  for key, value in _LABEL.findall(label_text)}
        result[name].append({"labels": labels, "value": value})
    return result


def rank_zero_running(metrics: dict[str, list[dict[str, Any]]]) -> float | None:
    rows = [row for row in metrics.get(_RUNNING, [])
            if row["labels"].get("tp_rank") == "0"]
    if any("moe_ep_rank" in row["labels"] for row in rows):
        rows = [row for row in rows if row["labels"].get("moe_ep_rank") == "0"]
    values = [row["value"] for row in rows]
    return max(values) if values else None


def generation_delta(before: dict[str, list[dict[str, Any]]],
                     after: dict[str, list[dict[str, Any]]]) -> float | None:
    def keyed(metrics):
        return {tuple(sorted(row["labels"].items())): row["value"]
                for row in metrics.get(_GENERATED, [])}
    old, new = keyed(before), keyed(after)
    deltas = [new[key] - value for key, value in old.items()
              if key in new and new[key] >= value]
    return max(deltas) if deltas else None


def graph_proof(line: str, workers: int = 32) -> bool:
    """Match one native rank-zero decode log line at the requested width."""
    if "Decode batch" not in line or not re.search(r"\bTP0\b", line):
        return False
    running = re.search(r"#running-req:\s*(\d+)", line)
    graph = re.search(r"cuda(?:\s+|_)graph\s*[:=]\s*(True|true)", line)
    return bool(running and int(running.group(1)) >= workers and graph)


def _get(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"Accept": "text/plain"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "Accept": "application/json",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("generation response is not a JSON object")
    return value


def _log_offset(path: pathlib.Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _new_graph_lines(path: pathlib.Path, offset: int, workers: int) -> list[str]:
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return [line for line in text.splitlines() if graph_proof(line, workers)]


def evaluate_gates(successful_replies: int, workers: int,
                   peak_running: float | None, generated_delta: float | None,
                   graph_lines: list[str]) -> dict[str, bool]:
    return {
        "32_successful_256_token_replies": successful_replies == workers == 32,
        "native_rank0_peak_running_at_least_32": peak_running is not None and peak_running >= 32,
        "native_generation_counter_increased": generated_delta is not None and generated_delta > 0,
        "rank0_decode_graph_line_at_32": bool(graph_lines),
    }


def run_check(base_url: str, server_log: pathlib.Path, workers: int = 32,
              max_tokens: int = 256, timeout: float = 600,
              poll_interval: float = 0.1) -> dict[str, Any]:
    if workers != 32:
        raise ValueError("this check requires exactly 32 workers")
    if max_tokens != 256:
        raise ValueError("this check requires exactly 256 generated tokens")
    base_url = base_url.rstrip("/")
    metrics_url = base_url + "/metrics"
    completions_url = base_url + "/v1/completions"
    before_text = _get(metrics_url, 10).decode("utf-8", errors="replace")
    before = parse_metrics(before_text)
    log_offset = _log_offset(server_log)
    started = time.time()
    barrier = threading.Barrier(workers)
    salts = [uuid.uuid4().hex for _ in range(workers)]
    samples: list[dict[str, Any]] = []
    peak_running: float | None = None
    stop_monitor = threading.Event()

    def monitor() -> None:
        nonlocal peak_running
        while not stop_monitor.is_set():
            try:
                text = _get(metrics_url, 5).decode("utf-8", errors="replace")
                running = rank_zero_running(parse_metrics(text))
                if running is not None:
                    peak_running = running if peak_running is None else max(peak_running, running)
            except Exception:
                pass
            stop_monitor.wait(poll_interval)

    monitor_thread = threading.Thread(target=monitor, name="native-metrics-poll", daemon=True)
    monitor_thread.start()

    def generate(index: int) -> dict[str, Any]:
        salt = salts[index]
        prompt = f"Reply with a short numbered sequence. Request salt {salt}. Begin:"
        payload = {
            "model": "flashnext", "prompt": prompt, "max_tokens": max_tokens,
            "temperature": 0, "ignore_eos": True, "stream": False,
            "cache_salt": salt,
        }
        barrier.wait(timeout=min(timeout, 60))
        response = _post_json(completions_url, payload, timeout)
        usage = response.get("usage") or {}
        choices = response.get("choices") or []
        if not choices:
            raise ValueError("generation response has no choice")
        choice = choices[0]
        return {
            "index": index, "salt": salt,
            "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "response_id": response.get("id"),
        }

    errors = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(generate, index) for index in range(workers)]
            for future in concurrent.futures.as_completed(futures, timeout=timeout):
                try:
                    samples.append(future.result())
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {str(exc)[:240]}")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {str(exc)[:240]}")
    finally:
        stop_monitor.set()
        monitor_thread.join(timeout=5)

    try:
        after_text = _get(metrics_url, 10).decode("utf-8", errors="replace")
        after = parse_metrics(after_text)
    except Exception as exc:
        errors.append(f"final metrics: {type(exc).__name__}: {str(exc)[:180]}")
        after = {_RUNNING: [], _GENERATED: []}
    delta = generation_delta(before, after)
    graph_lines = _new_graph_lines(server_log, log_offset, workers)
    successful = [row for row in samples
                  if row.get("completion_tokens") == max_tokens
                  and row.get("finish_reason") == "length"]
    gates = evaluate_gates(len(successful), workers, peak_running, delta, graph_lines)
    return {
        "schema": "sglang.concurrent_decode_check.v1",
        "started_unix": started, "finished_unix": time.time(),
        "base_url": base_url, "workers": workers, "max_tokens": max_tokens,
        "barrier": True, "unique_salts": len(set(salts)),
        "successful_replies": len(successful), "responses": samples,
        "errors": errors, "native_rank0_peak_running": peak_running,
        "native_generation_tokens_delta": delta,
        "decode_graph_proof_lines": graph_lines,
        "gates": gates, "passed": all(gates.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8003")
    parser.add_argument("--server-log", type=pathlib.Path,
                        default=pathlib.Path("results/combined_profile/server.log"))
    parser.add_argument("--output", type=pathlib.Path,
                        default=pathlib.Path("results/concurrent_decode_check.json"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--poll-interval", type=float, default=0.1)
    args = parser.parse_args(argv)
    result = run_check(args.base_url, args.server_log, args.workers,
                       args.max_tokens, args.timeout, args.poll_interval)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"passed": result["passed"], "gates": result["gates"],
                      "successful_replies": result["successful_replies"],
                      "native_rank0_peak_running": result["native_rank0_peak_running"],
                      "native_generation_tokens_delta": result["native_generation_tokens_delta"],
                      "decode_graph_proof_lines": len(result["decode_graph_proof_lines"]),
                      "output": str(args.output)}, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
