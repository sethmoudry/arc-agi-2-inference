import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("analyze_results", ROOT / "vendor/analyze_results.py")
analyze = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyze)


def test_mixed_arm_summary_keeps_600s_failure_and_excludes_probe(tmp_path):
    host_results = tmp_path / "results" / "host" / "results"
    good_dir = host_results / "arm_good"
    short_dir = host_results / "probe_short"
    failed_dir = host_results / "arm_failed"
    for directory in (good_dir, short_dir, failed_dir):
        directory.mkdir(parents=True)

    base = {
        "schema": "sglang.sglang_replay.v1", "status": "completed",
        "requested_seconds": 600, "elapsed_s": 600.1, "workers": 24,
        "client_in_flight_request_peak": 21, "generation_tok_s": 12.5,
        "prefill_tok_s": 80.0, "command_sha256": "abc123",
        "samples": [
            {"kv_used_tokens": [10, 12], "kv_evictable_tokens": [90, 80],
             "running": [3, 4], "waiting": [1, 0]},
            {"kv_used_tokens": [20, 18], "kv_evictable_tokens": [70, 60],
             "running": [6, 5], "waiting": [2, 3]},
        ],
        "queue_time_seconds_delta": {"mean_seconds": 2.0, "count_delta": 3,
                                      "sum_seconds_delta": 6.0},
        "per_stage_req_latency_seconds_delta": {
            "prefill_forward": {"mean_seconds": 4.0}},
        "effective_host_hit_tokens_delta": 40, "evicted_tokens_delta": 5,
        "turn_records": [
            {"completion_tokens": 120, "spec_verify_ct": 30,
             "server_inference_elapsed_s": 0.3, "server_prefill_elapsed_s": 0.2,
             "server_e2e_latency_s": 0.5},
            {"completion_tokens": 60, "spec_verify_ct": 15,
             "server_inference_elapsed_s": 0.5, "server_e2e_latency_s": 0.7},
        ],
        "errors": [],
    }
    (good_dir / "replay_sglang_24_good.json").write_text(json.dumps(base))
    short = dict(base, requested_seconds=30)
    (short_dir / "replay_sglang_24_short.json").write_text(json.dumps(short))
    failed = dict(base, status="failed", errors=[{"stage": "metrics", "error": "down"}],
                  effective_host_hit_tokens_delta=None)
    (failed_dir / "replay_sglang_24_failed.json").write_text(json.dumps(failed))

    output = analyze.write_outputs(tmp_path)
    result = output["summary"]
    assert all(Path(path).is_file() for path in output["paths"].values())
    assert "30-second probes" in Path(output["paths"]["markdown"]).read_text()
    assert [arm["arm"] for arm in result["arms"]] == ["arm_failed", "arm_good"]
    assert len(result["excluded_files"]) == 1
    good = next(arm for arm in result["arms"] if arm["arm"] == "arm_good")
    assert good["active_kv_tokens_mean"] == 16
    assert good["active_kv_tokens_peak"] == 20
    assert good["evictable_kv_tokens_mean"] == 80
    assert good["running_requests_mean"] == 5
    assert good["waiting_requests_peak"] == 3
    assert good["queue_latency_mean_seconds"] == 2
    assert good["completion_tokens_per_spec_verify"] == 4
    assert good["profile_command_sha256"] == "abc123"
    assert good["valid_measurement"] is True
    assert good["server_inference_elapsed"] == {"mean_seconds": 0.4, "observation_count": 2}
    assert good["server_prefill_elapsed"] == {"mean_seconds": 0.2, "observation_count": 1}
    assert good["server_e2e_latency"] == {"mean_seconds": 0.6, "observation_count": 2}
    failed_row = next(arm for arm in result["arms"] if arm["arm"] == "arm_failed")
    assert failed_row["status"] == "failed"
    assert failed_row["effective_host_hit_tokens_delta"] is None
    assert failed_row["valid_measurement"] is False


def test_dcp_capacity_uses_virtual_cache_gauge_sum_not_physical_api_rows():
    sample = {
        "max_total_num_tokens": [295104.0],
        "kv_used_tokens": [10208.0],
        "kv_evictable_tokens": [80000.0],
        "raw_series": {
            "sglang:kv_available_tokens": {"{\"tp_rank\":\"0\"}": 500000.0},
            "sglang:max_total_num_tokens": {"{\"tp_rank\":\"0\"}": 295104.0},
        },
    }
    result = analyze._kv_capacity({"samples": [sample]})
    assert result["max_total_num_tokens_metric_peak"] == 295104
    assert result["gauge_sum_capacity_tokens_peak"] == 590208
    assert result["capacity_tokens"] == 590208
    assert result["active_usage_peak_percent"] < 100
    summary = analyze.summarize_arm(
        Path("arm/replay_sglang_24.json"),
        {"samples": [sample], "status": "failed", "errors": [], "turn_records": []},
    )
    assert summary["kv_capacity_tokens"] == 590208
    assert summary["kv_capacity_max_total_metric_peak"] == 295104
    assert summary["active_kv_usage_peak_percent"] < 100
