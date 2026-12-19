from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE = Path(__file__).parents[1] / "vendor" / "concurrent_decode_check.py"
SPEC = importlib.util.spec_from_file_location("concurrent_decode_check", MODULE)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def test_metrics_parser_reads_rank_zero_running_and_generation_counter():
    parsed = check.parse_metrics("""
# HELP sglang:num_running_reqs Running requests
sglang:num_running_reqs{engine_type="unified",model_name="flashnext",moe_ep_rank="0",tp_rank="0"} 32.0
sglang:num_running_reqs{engine_type="unified",model_name="flashnext",moe_ep_rank="1",tp_rank="0"} 0.0
sglang:generation_tokens_total{engine_type="unified",model_name="flashnext",tp_rank="0"} 256.0
""")
    assert check.rank_zero_running(parsed) == 32
    assert check.generation_delta(
        check.parse_metrics('sglang:generation_tokens_total{engine_type="unified",model_name="flashnext",tp_rank="0"} 2'),
        parsed,
    ) == 254


def test_graph_proof_requires_tp0_32_requests_and_cuda_graph():
    line = "[TP0 EP0] Decode batch, #new-seq: 32, #running-req: 32, cuda graph: True"
    assert check.graph_proof(line)
    assert not check.graph_proof(line.replace("TP0", "TP1"))
    assert not check.graph_proof(line.replace("#running-req: 32", "#running-req: 31"))
    assert not check.graph_proof(line.replace("cuda graph: True", "cuda graph: False"))


def test_result_gate_fails_if_any_proof_is_missing():
    passed = check.evaluate_gates(32, 32, 32, 8192, ["native proof"])
    assert all(passed.values())
    failed = check.evaluate_gates(32, 32, 31, 8192, ["native proof"])
    assert not all(failed.values())
    assert not failed["native_rank0_peak_running_at_least_32"]


def test_live_client_sends_distinct_cache_salts_for_all_32_requests(monkeypatch, tmp_path):
    import threading
    lock = threading.Lock()
    sent = []
    polls = 0
    def get(url, timeout):
        nonlocal polls
        with lock:
            polls += 1
            generated = polls * 8192
        return (f'sglang:num_running_reqs{{tp_rank="0"}} 32\n'
                f'sglang:generation_tokens_total{{tp_rank="0"}} {generated}\n').encode()
    def post(url, payload, timeout):
        with lock:
            sent.append(dict(payload))
        return {'usage': {'completion_tokens': 256},
                'choices': [{'finish_reason': 'length'}]}
    monkeypatch.setattr(check, '_get', get)
    monkeypatch.setattr(check, '_post_json', post)
    monkeypatch.setattr(check, '_new_graph_lines', lambda *args: ['native graph proof'])
    result = check.run_check('http://cpu-fixture', tmp_path/'server.log', timeout=10)
    assert result['passed']
    assert not result['errors']
    assert len(sent) == 32
    assert len({body['cache_salt'] for body in sent}) == 32
    assert {body['cache_salt'] for body in sent} == {row['salt'] for row in result['responses']}
    assert all(body['max_tokens'] == 256 for body in sent)
