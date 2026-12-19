import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sglang_quick_hot_test", ROOT / "vendor" / "quick_hot_sglang.py"
)
QUICK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QUICK)


def test_hot_payload_keeps_prompt_and_disables_prompt_id_response():
    case = {
        "rendered_ids": [10, 11, 12], "messages": [{"role": "user", "content": "puzzle"}],
        "target": {"completion_tokens": 500, "seed": 7}, "temperature": 0.7,
    }
    payload, image_count = QUICK.build_hot_payload(case, 512, "hot-rid")
    assert payload["input_ids"] == [10, 11, 12]
    assert payload["sampling_params"]["max_new_tokens"] == 512
    assert payload["return_prompt_token_ids"] is False
    assert payload["stream"] is True
    assert payload["rid"] == "hot-rid"
    assert image_count == 0


def test_reuse_receipt_matches_exact_rendered_ids_and_changes_only_cache_salt():
    case = {
        "rendered_ids": [10, 11, 12], "messages": [{"role": "user", "content": "puzzle"}],
        "target": {"completion_tokens": 500, "seed": 7}, "temperature": 0.7,
    }
    nonmatch = {**case, "rendered_ids": [10, 11, 13]}
    with tempfile.TemporaryDirectory() as temp:
        receipt = Path(temp) / "shared_preloads.json"
        receipt.write_text(json.dumps({
            "schema": "sglang.shared_host_preloads.v1",
            "preloads": [{"prompt_ids_sha256": QUICK._sha_ids(case["rendered_ids"]),
                          "cache_salt": "shared-churn-unique"}],
        }))
        summary = QUICK.attach_host_preloads([case, nonmatch], receipt)
    assert summary["matched_cases"] == 1
    assert case["cache_salt"] == "shared-churn-unique"
    assert "cache_salt" not in nonmatch
    plain, _ = QUICK.build_hot_payload({k: v for k, v in case.items() if k != "cache_salt"}, 512, "rid")
    reused, _ = QUICK.build_hot_payload(case, 512, "rid")
    assert reused.pop("cache_salt") == "shared-churn-unique"
    assert reused == plain


def test_reused_preload_accepts_native_gpu_hit_and_rejects_zero_cache_hit():
    reused = {"cache_salt": "shared-churn-unique"}
    gpu_hit = {"meta_info": {"cached_tokens": 17,
                              "cached_tokens_details": {"device": 17, "host": 0}}}
    assert QUICK._cache_hit_counters(gpu_hit) == {
        "cached_tokens": 17, "host_cached_tokens": 0, "device_cached_tokens": 17}
    assert QUICK._reused_preload_error(reused, gpu_hit) is None
    cold = {"meta_info": {"cached_tokens": 0,
                          "cached_tokens_details": {"device": 0, "host": 0}}}
    assert QUICK._reused_preload_error(reused, cold) is not None


def test_staggered_preloads_wait_for_each_mocked_http_batch():
    active = 0
    lock = threading.Lock()
    admitted = []
    completed = set()

    def mocked_http_preload(index, case):
        nonlocal active
        with lock:
            assert completed.issuperset(range(index // 4 * 4))
            admitted.append(index)
            active += 1
        time.sleep(0.005)
        with lock:
            active -= 1
            completed.add(index)
        return {"case_index": index, "finished": True, "error": None}

    rows, errors, admission = QUICK._run_warmup_batches(
        list(range(32)), 32, mocked_http_preload, 4
    )

    assert not errors
    assert len(rows) == 32
    assert sorted(admitted) == list(range(32))
    assert admission["requested_step_size"] == 4
    assert admission["actual_batch_sizes"] == [4] * 8
    assert admission["requests_admitted"] == 32
    assert admission["max_concurrent_requests"] == 4


def test_staggered_preloads_stop_after_a_failed_mocked_http_batch():
    admitted = []

    def mocked_http_preload(index, case):
        admitted.append(index)
        return {"case_index": index, "finished": index != 1,
                "error": None if index != 1 else "prefill failed"}

    rows, errors, admission = QUICK._run_warmup_batches(
        list(range(8)), 8, mocked_http_preload, 2
    )

    assert admitted == [0, 1]
    assert len(rows) == 2
    assert len(errors) == 1
    assert admission["actual_batch_sizes"] == [2]
    assert admission["requests_admitted"] == 2


def test_staggered_preloads_stop_after_mocked_http_exception():
    admitted = []

    def mocked_http_preload(index, case):
        admitted.append(index)
        if index == 0:
            raise TimeoutError("mock HTTP timeout")
        return {"case_index": index, "finished": True, "error": None}

    rows, errors, admission = QUICK._run_warmup_batches(
        list(range(8)), 8, mocked_http_preload, 2
    )

    assert sorted(admitted) == [0, 1]
    assert len(rows) == 1
    assert errors[0]["case_index"] == 0
    assert "TimeoutError" in errors[0]["error"]
    assert admission["actual_batch_sizes"] == [2]


def test_default_preload_admission_keeps_one_full_concurrent_batch():
    rows, errors, admission = QUICK._run_warmup_batches(
        list(range(32)), 32,
        lambda index, case: {"case_index": index, "finished": True, "error": None},
        None,
    )

    assert not errors
    assert len(rows) == 32
    assert admission["requested_step_size"] is None
    assert admission["effective_step_size"] == 32
    assert admission["actual_batch_sizes"] == [32]
