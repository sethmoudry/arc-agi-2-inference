import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sglang_feature_monitor_test", ROOT / "vendor" / "feature_monitor.py")
feature_monitor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(feature_monitor)


class FeatureMonitorTests(unittest.TestCase):
    def test_local_metrics_and_exact_graph_startup_receipts(self):
        plan = {"environment": {"SGLANG_LOCAL_METRICS": "1", "SGLANG_HICACHE_DRAIN_ON_RESET": "1",
                                "PROMETHEUS_MULTIPROC_DIR": "/tmp/sglang-metrics-test"},
                "options": {"--cuda-graph-bs-decode": [24, 32],
                            "--disable-cuda-graph-padding": None}}
        lines = feature_monitor.startup_lines(plan, "/unused")
        self.assertIn("SGLANG_FEATURE metrics local_shared_files=true directory=/tmp/sglang-metrics-test rank=0", lines)
        self.assertIn("SGLANG_FEATURE cuda_graphs sizes=24,32 padding=false rank=0", lines)
        self.assertIn("SGLANG_FEATURE reset_drain device_fence=true storage_backend=disabled rank=0", lines)

    def test_image_memory_line_reports_limits_and_native_transient_peak(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "server.log"
            log.write_text(
                "2026-10-28 WARNING probe.py:5 SGLANG_PRE_KV_MEASURED_RESERVE "
                "{'distributed_max_encoder_peak_bytes': 536870912, "
                "'profile_capture_hidden_mode': 'FULL', 'synthetic_prefix_cache': True}\n")
            plan = {
                "image_memory_profile": True,
                "options": {
                    "--limit-mm-data-per-request": '{"image":32,"video":0}',
                    "--mm-preprocess-cache-size-mb": "4096",
                },
                "environment": {
                    "SGLANG_VLM_CACHE_SIZE_MB": "100",
                    "SGLANG_QWEN4_PLE_INPLACE_SILU": "1",
                    "SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE": "1",
                    "SGLANG_MM_ENCODER_MAX_ITEMS": "2",
                },
            }
            log.write_text(log.read_text() + "SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE active=true\n")
            lines = feature_monitor.startup_lines(plan, temp, server_log=log)
        image_line = next(line for line in lines if "image_memory" in line)
        self.assertEqual(image_line,
            "SGLANG_FEATURE image_memory max_pixels=1048576 images_per_request=32 "
            "video_per_request=0 processor_cache_mb=4096 embedding_cache_mb=100 "
            "global_embedding_cache=false image_hash_reuse=content_hash "
            "encoder_peak_gb=0.500 encoder_peak_kind=upper_bound "
            "profile_hidden_mode=FULL ple_inplace_silu=true "
            "qwen4_raw_feature_defer=true qwen4_raw_feature_defer_fired=true mm_encoder_max_items=2 "
            "ple_inplace_residual=true ple_release_dead_buffers=true unit=GiB rank=0")

    def test_image_memory_peak_is_unavailable_without_distributed_native_peak(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "server.log"
            log.write_text('SGLANG_PRE_KV_MEASURED_RESERVE {"transient_peak_bytes":123}\n')
            self.assertEqual(feature_monitor.measured_transient_peak_gb(log), "unavailable")

    def test_startup_lines_report_native_draft_allocation(self):
        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp)
            (draft / "weights.bin").write_bytes(b"x" * 1000)
            server_log = Path(temp) / "server.log"
            server_log.write_text(_memory_log_fixture())
            readiness = Path(temp) / "feature_boot_snapshot.json"
            readiness.write_text(json.dumps({"gpu": [
                {"index": rank, "free_mib": free}
                for rank, free in enumerate((600, 540, 489, 520))
            ]}))
            plan = {
                "options": {
                    "--max-mamba-cache-size": "64",
                    "--max-running-requests": "32",
                    "--dcp-size": "2",
                },
                "environment": {
                    "SGLANG_MAMBA_COMPACT_STATE": "1",
                    "SGLANG_QSA_DCP": "1",
                    "SGLANG_DRAFT_SHARED_DENSE": "1",
                },
            }
            lines = feature_monitor.startup_lines(
                plan, draft,
                {"max_mamba_cache_size": 64, "max_running_requests": 32, "dcp_size": 2},
                admission_step=1, server_log=server_log,
                readiness_snapshot=readiness)
        self.assertEqual(len(lines), 8)
        self.assertIn("compact_mamba slots=64 running=32 states_per_request=2 rank=0", lines[0])
        self.assertIn("pair_split phase=2 dcp=2 rank=0", lines[1])
        self.assertIn("drafter shared_head_embed=true draft_gb=0.410 moe_chunk_tokens=unavailable rank=0", lines[2])
        self.assertTrue(all("SGLANG_FEATURE memory_budget" in line for line in lines[3:7]))
        self.assertEqual(lines[3].split()[-1], "rank=0")
        self.assertEqual(lines[6].split()[-1], "rank=3")
        self.assertIn("free_after_graphs_gb=0.840 free_ready_gb=0.586", lines[3])
        self.assertIn("startup_late_gb=0.254", lines[3])
        self.assertIn("free_ready_gb=0.478", lines[5])
        self.assertIn("startup_late_gb=0.362", lines[5])
        self.assertEqual(lines[7], "SGLANG_FEATURE staggered_admission step=1 rank=0")

    def test_memory_budget_uses_per_rank_native_allocations(self):
        with tempfile.TemporaryDirectory() as temp:
            server_log = Path(temp) / "server.log"
            server_log.write_text(_memory_log_fixture())
            rows = feature_monitor._memory_budget_values(server_log)
            line = feature_monitor.memory_budget_line(server_log)
            lines = feature_monitor.memory_budget_lines(server_log)
            base_only = Path(temp) / "base-reserve.log"
            base_only.write_text(_memory_log_fixture().replace(
                "'held_reserve_bytes': 934217728, ", ""))
            base_rows = feature_monitor._memory_budget_values(base_only)
        self.assertEqual(set(rows), {0, 1, 2, 3})
        self.assertAlmostEqual(rows[0]["weights_gb"], 14.04)
        self.assertAlmostEqual(rows[0]["draft_gb"], 0.41)
        self.assertAlmostEqual(rows[0]["mamba_gb"], 0.92)
        self.assertAlmostEqual(rows[0]["kv_gb"], 3.36)
        self.assertAlmostEqual(rows[0]["reserve_gb"], 0.870, places=3)
        self.assertTrue(rows[0]["reserve_released"])
        self.assertAlmostEqual(rows[0]["measured_transient_gb"], 0.250, places=3)
        self.assertAlmostEqual(rows[0]["workspace_gb"], 351369700 / (1024 ** 3), places=6)
        self.assertAlmostEqual(rows[0]["graphs_gb"], 0.63, places=2)
        self.assertAlmostEqual(rows[0]["graphs_allocated_gb"], 0.61, places=2)
        self.assertAlmostEqual(rows[0]["free_after_graphs_gb"], 0.84, places=2)
        self.assertIn("weights_gb=14.040 draft_gb=0.410 mamba_gb=0.920 kv_gb=3.360", line)
        self.assertIn("reserve_gb=0.870", line)
        self.assertIn("reserve_released=true measured_transient_gb=0.250 graphs_gb=0.630", line)
        self.assertIn("workspace_gb=0.327", line)
        self.assertIn("free_after_graphs_gb=0.840 free_ready_gb=unavailable startup_late_gb=unavailable unit=GiB rank=0", line)
        self.assertIn("other_gb=", line)
        expected_other = (
            rows[0]["total_gb"] - rows[0]["free_after_graphs_gb"]
            - rows[0]["weights_gb"] - rows[0]["draft_gb"] - rows[0]["mamba_gb"]
            - rows[0]["kv_gb"] - rows[0]["graphs_gb"] - rows[0]["workspace_gb"]
        )
        self.assertAlmostEqual(float(line.split("other_gb=")[1].split()[0]), expected_other, places=3)
        self.assertEqual(len(lines), 4)
        self.assertEqual(line, lines[0])

        self.assertAlmostEqual(base_rows[0]["reserve_gb"], 800000000 / (1024 ** 3), places=3)

    def test_memory_budget_stays_unavailable_without_all_rank_snapshots(self):
        with tempfile.TemporaryDirectory() as temp:
            server_log = Path(temp) / "server.log"
            server_log.write_text(_memory_log_fixture().replace('"rank":3', '"rank":2'))
            self.assertIsNone(feature_monitor.memory_budget_line(server_log))

    def test_readiness_snapshot_keeps_rank_free_separate_from_graph_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            server_log = Path(temp) / "server.log"
            server_log.write_text(_memory_log_fixture())
            readiness = Path(temp) / "feature_boot_snapshot.json"
            readiness.write_text(json.dumps({"gpu": [
                {"index": rank, "free_mib": free}
                for rank, free in enumerate((600, 540, 489, 520))
            ]}))
            lines = feature_monitor.memory_budget_lines(server_log, readiness)
        self.assertIn("free_after_graphs_gb=0.840 free_ready_gb=0.586", lines[0])
        self.assertIn("free_after_graphs_gb=0.840 free_ready_gb=0.478", lines[2])

    def test_draft_weight_uses_native_load_log_without_graph_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            server_log = Path(temp) / "server.log"
            text = _memory_log_fixture()
            text = "\n".join(
                line for line in text.splitlines()
                if "SGLANG_MEMORY_SNAPSHOT" not in line
            )
            server_log.write_text(text)
            self.assertEqual(feature_monitor.native_draft_weight_gb(server_log), 0.41)
            self.assertIsNone(feature_monitor.memory_budget_line(server_log))

    def test_missing_or_ambiguous_native_metrics_are_unavailable(self):
        body = '''
sglang:kv_used_tokens{engine_type="unified",model_name="flashnext",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 25
sglang:kv_used_tokens{engine_type="unified",model_name="flashnext",moe_ep_rank="0",pp_rank="0",tp_rank="1"} 99
sglang:mamba_used_tokens{engine_type="unified",model_name="flashnext",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 4
sglang:spec_accept_length{engine_type="unified",model_name="flashnext",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 1.75
sglang:prefill_effective_tokens_total{engine_type="unified",model_name="flashnext",moe_ep_rank="0",mode="host_hit",pp_rank="0",tp_rank="0"} 120
'''
        result = feature_monitor.parse_rank_zero_metrics(body)
        self.assertEqual(result["kv_used_tokens"], 25)
        self.assertEqual(result["mamba_slots_used"], 4)
        self.assertEqual(result["accept_length"], 1.75)
        self.assertEqual(result["host_hits"], 120)
        missing = feature_monitor.parse_rank_zero_metrics("")
        self.assertEqual(set(missing.values()), {None})

    def test_duplicate_rank_zero_gauge_is_not_summed(self):
        body = '''
sglang:kv_used_tokens{engine_type="unified",model_name="a",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 25
sglang:kv_used_tokens{engine_type="unified",model_name="b",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 30
'''
        self.assertIsNone(feature_monitor.parse_rank_zero_metrics(body)["kv_used_tokens"])

    def test_native_logical_pool_capacity_requires_three_matching_gauges(self):
        labels = 'engine_type="unified",model_name="flashnext",moe_ep_rank="0",pp_rank="0",tp_rank="0"'
        body = "\n".join((
            f"sglang:kv_available_tokens{{{labels}}} 320.0",
            f"sglang:kv_evictable_tokens{{{labels}}} 284736.0",
            f"sglang:kv_used_tokens{{{labels}}} 1000.0",
        ))
        self.assertEqual(feature_monitor.parse_rank_zero_metrics(body)["kv_pool_tokens"], 286056.0)
        mismatch = body.replace('model_name="flashnext",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 284736.0',
            'model_name="other",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 284736.0')
        self.assertIsNone(feature_monitor.parse_rank_zero_metrics(mismatch)["kv_pool_tokens"])

    def test_measured_peak_parser_uses_distributed_max_field(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "server.log"
            log.write_text('warning SGLANG_PRE_KV_MEASURED_RESERVE {"measured_peak_bytes":10,"distributed_max_measured_peak_bytes":1234567890}\n')
            self.assertEqual(feature_monitor.measured_peak_bytes(log), 1234567890)
        self.assertEqual(feature_monitor.kv_reserve_line(1234567890, 286056.0, 12.5),
            "SGLANG_FEATURE kv_reserve measured_peak_gb=1.150 pool_tokens=286056 free_after_graphs_gb=12.500 rank=0")
        self.assertIsNone(feature_monitor.kv_reserve_line(None, 1.0, 2.0))

    def test_measured_peak_parser_accepts_logged_python_dict_repr(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "server.log"
            log.write_text(
                "2026-10-28 10:00:00 WARNING pre_kv.py:42 "
                "SGLANG_PRE_KV_MEASURED_RESERVE "
                "{'measured_peak_bytes': 935262720, "
                "'distributed_max_measured_peak_bytes': 935262720, "
                "'reserve_mib': 892, 'synthetic_prefix_cache': True, "
                "'measurement': 'probe', 'coverage': 'full'}\n")
            self.assertEqual(feature_monitor.measured_peak_bytes(log), 935262720)

    def test_minute_sample_uses_counter_delta_and_keeps_missing_unavailable(self):
        first = {"host_hits": 20.0, "mamba_slots_used": None,
                 "kv_used_tokens": 40.0, "accept_length": 2.0}
        second = {"host_hits": 27.0, "mamba_slots_used": None,
                  "kv_used_tokens": 50.0, "accept_length": 1.5}
        alive = iter((True, True, False))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "counters.jsonl"
            with patch.object(feature_monitor, "_metrics", side_effect=(first, second)), \
                 patch.object(feature_monitor, "_server_alive", side_effect=lambda _pid: next(alive)), \
                 patch.object(feature_monitor.time, "sleep", return_value=None), \
                 patch("builtins.print") as printed:
                feature_monitor.monitor("http://unused", 1, output, interval=60, max_samples=1)
            line = printed.call_args.args[0]
            self.assertIn("host_hits=7", line)
            self.assertIn("mamba_slots_used=unavailable", line)
            self.assertIn("kv_used_tokens=50", line)
            self.assertIn("accept_length=1.5000", line)
            row = __import__("json").loads(output.read_text())
            self.assertEqual(row["host_hits"], 7.0)

    def test_kv_reserve_waits_for_first_long_and_emits_once(self):
        current = {"host_hits": 10.0, "mamba_slots_used": 4.0,
                   "kv_used_tokens": 20.0, "accept_length": 1.0,
                   "kv_pool_tokens": 300.0}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            log = root / "server.log"
            log.write_text('SGLANG_PRE_KV_MEASURED_RESERVE {"distributed_max_measured_peak_bytes":2000000000}\n')
            marker = root / "first-long.json"
            marker.write_text('{"status":"PASS"}')
            output = root / "counters.jsonl"
            alive = iter((True, True, False))
            with patch.object(feature_monitor, "_metrics", side_effect=(current, current)), \
                 patch.object(feature_monitor, "_server_alive", side_effect=lambda _pid: next(alive)), \
                 patch.object(feature_monitor.time, "sleep", return_value=None), \
                 patch("builtins.print") as printed:
                feature_monitor.monitor("http://unused", 1, output, interval=60, max_samples=1,
                    server_log=log, first_long_receipt=marker, free_after_graphs_gb=13.25)
            lines = [call.args[0] for call in printed.call_args_list]
            reserve = [line for line in lines if "SGLANG_FEATURE kv_reserve" in line]
            self.assertEqual(reserve, ["SGLANG_FEATURE kv_reserve measured_peak_gb=1.863 pool_tokens=300 free_after_graphs_gb=13.250 rank=0"])
            self.assertEqual(len(output.read_text().splitlines()), 1)


def _memory_log_fixture():
    rows = []
    for rank in range(4):
        rows.extend((
            f"[10:00:00 TP{rank}] Load weight end. type=Qwen4ExpForConditionalGeneration, mem usage=14.04 GB.",
            f"[10:00:01 TP{rank}] Load weight end. type=Qwen4ExpForCausalLMMTP, mem usage=0.41 GB.",
            f"[10:00:02 TP{rank}] Mamba Cache is allocated (temporary). max_mamba_cache_size: 64, conv_state size: 0.01GB, ssm_state size: 0.02GB intermediate_ssm_state_cache size: 0.00GB intermediate_conv_window_cache size: 0.00GB",
            f"[10:00:03 TP{rank}] Mamba Cache is allocated (final). max_mamba_cache_size: 64, conv_state size: 0.03GB, ssm_state size: 0.86GB intermediate_ssm_state_cache size: 0.00GB intermediate_conv_window_cache size: 0.03GB",
            f"[10:00:04 TP{rank}] KV Cache is allocated. dtype: fp8, #tokens: 4,096, K size: 0.01 GB, V size: 0.01 GB",
            f"[10:00:05 TP{rank}] KV Cache is allocated. dtype: fp8, #tokens: 501,696, K size: 1.44 GB, V size: 1.44 GB",
            f"[10:00:05 TP{rank}] KV Cache is allocated. dtype: fp8, #tokens: 1,003,392, K size: 0.24 GB, V size: 0.24 GB",
        ))
    rows.append("SGLANG_PRE_KV_MEASURED_RESERVE {'held_reserve_bytes': 934217728, 'distributed_max_required_reserve_bytes': 800000000, 'reserve_mib': 891, 'distributed_max_measured_peak_bytes': 935262720, 'distributed_max_transient_peak_bytes': 268435456, 'temporary_kv_pool_tokens': 4096}")
    rows.append("SGLANG_KV_AUX_RESERVE_RELEASED bytes=934217728")
    for rank in range(4):
        rows.append(f'[10:00:06 TP{rank}] SGLANG_INT3_PERSISTENT_WORKSPACE_PRE_KV {{"allocated_bytes":351369700}}')
        rows.append(f'SGLANG_MEMORY_SNAPSHOT {{"phase":"before_graphs","rank":{rank},"allocated_bytes":10000000000,"reserved_bytes":11000000000,"free_bytes":1500000000,"total_bytes":23665397760}}')
        rows.append(f'SGLANG_MEMORY_SNAPSHOT {{"phase":"after_graphs","rank":{rank},"allocated_bytes":10654838989,"reserved_bytes":11676354560,"free_bytes":901943132,"total_bytes":23665397760}}')
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    unittest.main()
