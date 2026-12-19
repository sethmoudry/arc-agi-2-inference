import importlib.util
import json
import pathlib
import types
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("replay_sglang", ROOT / "vendor/replay_sglang.py")
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def test_native_payload_keeps_rendered_multiturn_and_image_data():
    messages = [
        {"role": "system", "content": "Solve."},
        {"role": "user", "content": [{"type": "text", "text": "look"},
                                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}]},
        {"role": "assistant", "content": "prior answer"},
        {"role": "user", "content": "next"},
    ]
    rendered = [1, replay.IMAGE_START, replay.IMAGE_TOKEN, replay.IMAGE_TOKEN,
                replay.IMAGE_END, 2]
    payload, image_count = replay.build_payload(rendered, messages,
        {"completion_tokens": 23, "seed": 5}, 0.7, "rid")
    assert payload["input_ids"] == [1, replay.IMAGE_START, replay.IMAGE_TOKEN, replay.IMAGE_END, 2]
    assert payload["image_data"] == ["data:image/png;base64,abc"]
    assert payload["return_prompt_token_ids"] is True
    without_prompt_ids, _ = replay.build_payload(rendered, messages,
        {"completion_tokens": 23, "seed": 5}, 0.7, "rid",
        return_prompt_token_ids=False)
    assert without_prompt_ids["return_prompt_token_ids"] is False
    assert without_prompt_ids["input_ids"] == payload["input_ids"]
    assert image_count == 1
    assert payload["sampling_params"] == {"max_new_tokens": 23, "temperature": 0.7,
                                           "top_p": 0.95, "top_k": 20, "sampling_seed": 5}
    render = replay.build_render_payload(messages, {"completion_tokens": 23}, 0.7)
    assert render["chat_template_kwargs"] == {"preserve_thinking": True, "reasoning_effort": "xhigh"}


def test_prometheus_labels_and_counter_delta():
    parsed = replay.parse_prometheus('''# HELP sglang:gen_throughput generation
sglang:gen_throughput{tp_rank="0"} 12
sglang:gen_throughput{tp_rank="1"} 13
sglang:generation_tokens_total{tp_rank="0"} 100
sglang:generation_tokens_total{tp_rank="1"} 200
''')
    assert replay.metric_totals(parsed)["sglang:generation_tokens_total"] == 300
    assert replay.metric_totals(parsed)["sglang:gen_throughput"]["mean"] == 12.5


def test_lazy_retraction_counter_and_histogram_deltas():
    # SGLang creates a labeled counter series on first increment. A new label
    # after the baseline therefore has a source-verified zero baseline.
    assert replay._map_delta({}, {"{\"tp_rank\":\"0\"}": 2.0}) == {
        "{\"tp_rank\":\"0\"}": 2.0}

    before = {
        "queue_time_sum": {"rank0": 4.0, "rank1": 4.0},
        "queue_time_count": {"rank0": 2.0, "rank1": 2.0},
        "stage_latency_sum": {"request_process": 3.0, "prefill_forward": 8.0},
        "stage_latency_count": {"request_process": 1.0, "prefill_forward": 2.0},
    }
    after = {
        "queue_time_sum": {"rank0": 10.0, "rank1": 10.0},
        "queue_time_count": {"rank0": 4.0, "rank1": 4.0},
        "stage_latency_sum": {"request_process": 9.0, "prefill_forward": 20.0},
        "stage_latency_count": {"request_process": 3.0, "prefill_forward": 5.0},
    }
    queue = replay._histogram_delta(before, after, "queue_time_sum", "queue_time_count")
    assert sum(x["sum_seconds_delta"] for x in queue.values()) == 12.0
    assert sum(x["count_delta"] for x in queue.values()) == 4.0
    stages = replay._histogram_delta(before, after, "stage_latency_sum", "stage_latency_count")
    assert stages["request_process"] == {
        "sum_seconds_delta": 6.0, "count_delta": 2.0, "mean_seconds": 3.0}
    assert stages["prefill_forward"] == {
        "sum_seconds_delta": 12.0, "count_delta": 3.0, "mean_seconds": 4.0}


def _run_fake_server(tmp_path, mismatch=False, slow=False, sample_interval=0.03, workers=1,
                     return_prompt_token_ids=True):
    state = {"generated": 0, "slow": slow, "aborts": 0,
             "return_prompt_token_ids": return_prompt_token_ids}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path != "/metrics":
                self.send_error(404)
                return
            body = (f"sglang:gen_throughput{{tp_rank=\"0\"}} 10\n"
                    f"sglang:prompt_tokens_total{{tp_rank=\"0\"}} 0\n"
                    f"sglang:cached_tokens_total{{tp_rank=\"0\"}} 0\n"
                    f"sglang:generation_tokens_total{{tp_rank=\"0\"}} {state['generated']}\n"
                    f"sglang:realtime_tokens_total{{tp_rank=\"0\",mode=\"decode\"}} {state['generated']}\n"
                    f"sglang:realtime_tokens_total{{tp_rank=\"0\",mode=\"prefill_compute\"}} {state['generated'] * 2}\n"
                    "sglang:num_running_reqs{tp_rank=\"0\"} 0\n"
                    "sglang:num_queue_reqs{tp_rank=\"0\"} 0\n").encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(size)
            if self.path.startswith("/flush_cache"):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"Cache flushed.\n")
                return
            payload = json.loads(raw)
            if self.path == "/abort_request":
                state["aborts"] += 1
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/v1/chat/completions/render":
                assert payload["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
                response = {"token_ids": [11, 12]}
            else:
                assert self.path == "/generate"
                assert payload["input_ids"] == [11, 12]
                assert payload["return_prompt_token_ids"] is state["return_prompt_token_ids"]
                if state["slow"]:
                    time.sleep(0.2)
                state["generated"] += 2
                response = {"text": "reply", "output_ids": [4, 5],
                            "meta_info": {"id": payload["rid"], "prompt_tokens": 11,
                            "completion_tokens": 2, "cached_tokens": 3, "finish_reason": "length"}}
                if state["return_prompt_token_ids"]:
                    response["prompt_token_ids"] = [11, 99] if mismatch else [11, 12]
                body = ("data: " + json.dumps(response) + "\n\ndata: [DONE]\n\n").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except BrokenPipeError:
                    pass
                return
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(json.dumps({"task_id": "t1", "sample_temperature": 0.7,
        "final_request_messages": [{"role": "user", "content": "one"}],
        "generation_targets": [{"turn": 1, "completion_tokens": 9, "seed": 2}]}) + "\n")
    try:
        result = replay.run_replay(f"http://127.0.0.1:{server.server_port}", corpus_path,
                                   workers=workers, seconds=0.15, outdir=tmp_path / "out",
                                   sample_interval=sample_interval,
                                   return_prompt_token_ids=return_prompt_token_ids)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
    assert result["status"] == ("failed" if mismatch else "completed")
    assert result["turn_records"]
    if not slow:
        assert result["turn_records"][0]["prompt_tokens"] == 11
        assert result["turn_records"][0]["completion_tokens"] == 2
        expected_identity = (not mismatch) if return_prompt_token_ids else None
        assert result["turn_records"][0]["native_prompt_ids_exact"] is expected_identity
        assert result["turn_records"][0]["text_prefix"] == "reply"
        assert result["turn_records"][0]["text_suffix"] == "reply"
    if mismatch:
        assert len(result["turn_records"]) == 1
        assert "differ from render route" in result["turn_records"][0]["error"]
    assert result["return_prompt_token_ids"] is return_prompt_token_ids
    assert len(result["turn_records"][0]["render_prompt_sha256"]) == 64
    assert result["generation_tokens_realtime_counter_delta"] is not None
    assert result["prefill_tok_s"] is not None
    assert result["client_in_flight_request_peak"] >= 1
    assert result["turn_records"][0]["client_request_start_s"] >= 0
    assert result["turn_records"][0]["client_request_end_s"] >= result["turn_records"][0]["client_request_start_s"]
    if not mismatch:
        assert len(result["samples"]) >= 2
    assert pathlib.Path(result["result_path"]).is_file()
    return result, state


def test_fake_server_replay(tmp_path):
    _run_fake_server(tmp_path)


def test_prompt_id_mismatch_fails(tmp_path):
    result, _ = _run_fake_server(tmp_path, mismatch=True)
    assert result["status"] == "failed"
    assert len(result["turn_records"]) == 1


def test_prompt_ids_opt_out_keeps_render_and_output_ledger(tmp_path):
    result, _ = _run_fake_server(tmp_path, return_prompt_token_ids=False)
    record = result["turn_records"][0]
    assert result["status"] == "completed"
    assert result["errors"] == []
    assert result["return_prompt_token_ids"] is False
    assert record["return_prompt_token_ids"] is False
    assert record["render_prompt_tokens"] == 2
    assert record["render_prompt_sha256"]
    assert record["native_prompt_ids_exact"] is None
    assert record["completion_tokens"] == 2
    assert record["output_ids"] == [4, 5]


def test_primary_replay_receipt_records_prompt_id_mode(tmp_path, monkeypatch):
    primary_spec = importlib.util.spec_from_file_location(
        "host_driver_for_receipt_test", ROOT / "host_driver.py")
    primary = importlib.util.module_from_spec(primary_spec)
    primary_spec.loader.exec_module(primary)
    monkeypatch.setattr(primary, "ROOT", tmp_path)
    monkeypatch.setattr(primary, "URL", "http://127.0.0.1:8003")
    monkeypatch.setattr(primary, "digest", lambda _path: "test-sha")
    monkeypatch.setattr(primary, "write", lambda path, result: pathlib.Path(path).write_text(
        json.dumps(result)))
    monkeypatch.setattr(primary, "stamp", lambda *_args, **_kwargs: None)

    server = {"name": "arm_server"}
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/server.json").write_text(json.dumps(server))
    profile = tmp_path / "results/arm_server"
    profile.mkdir(parents=True)
    (profile / "command.json").write_text("{}")
    (profile / "server_info.json").write_text("{}")

    captured = {}
    def fake_run_replay(*_args, **kwargs):
        captured.update(kwargs)
        return {"status": "completed", "result_path": str(tmp_path / "result.json"),
                "errors": [], "elapsed_s": 600.0}
    fake_module = types.SimpleNamespace(run_replay=fake_run_replay)
    monkeypatch.setattr(primary, "load", lambda *_args: fake_module)
    primary.replay(types.SimpleNamespace(name="probe", workers=24, seconds=600,
                                         return_prompt_token_ids=False))
    saved = json.loads((tmp_path / "result.json").read_text())
    assert captured["return_prompt_token_ids"] is False
    assert saved["return_prompt_token_ids"] is False
    assert saved["serving_profile"]["return_prompt_token_ids"] is False


def test_periodic_metrics_samples(tmp_path):
    result, _ = _run_fake_server(tmp_path, sample_interval=0.02)
    periodic = [sample for sample in result["samples"]
                if sample["elapsed_s"] < result["requested_seconds"]]
    assert len(periodic) >= 2
    assert all("raw" in sample for sample in periodic)


def test_boundary_cutoff_is_not_an_error(tmp_path):
    result, state = _run_fake_server(tmp_path, slow=True)
    assert result["status"] == "completed"
    assert result["errors"] == []
    assert result["turn_records"]
    assert result["turn_records"][0]["intentional_boundary_cutoff"] is True
    assert state["aborts"] >= 1


def test_client_concurrency_evidence(tmp_path):
    result, _ = _run_fake_server(tmp_path, slow=True, workers=2)
    assert result["client_in_flight_request_peak"] == 2
    assert "separate from SGLang running requests" in result["concurrency_semantics"]


if __name__ == "__main__":
    test_native_payload_keeps_rendered_multiturn_and_image_data()
    test_prometheus_labels_and_counter_delta()
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        test_fake_server_replay(pathlib.Path(temp))
    with tempfile.TemporaryDirectory() as temp:
        _run_fake_server(pathlib.Path(temp), mismatch=True)
    with tempfile.TemporaryDirectory() as temp:
        test_boundary_cutoff_is_not_an_error(pathlib.Path(temp))
    print("CPU replay tests passed")
