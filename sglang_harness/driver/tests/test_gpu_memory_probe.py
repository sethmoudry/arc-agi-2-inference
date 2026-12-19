import importlib.util
import pathlib
import unittest


MODULE = pathlib.Path(__file__).parents[1] / "vendor" / "gpu_memory_probe.py"
SPEC = importlib.util.spec_from_file_location("gpu_memory_probe_under_test", MODULE)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class ParseAndAccountingTests(unittest.TestCase):
    def test_parse_nvidia_smi_csv_row_and_reject_header(self):
        self.assertEqual(
            probe.parse_nvidia_smi_row("0, 12288, 36864, 49152\n"),
            {"gpu_index": 0, "used_mib": 12288, "free_mib": 36864, "total_mib": 49152},
        )
        self.assertIsNone(probe.parse_nvidia_smi_row("index, memory.used [MiB]"))

    def test_window_uses_pre_request_baseline_and_per_gpu_extrema(self):
        samples = [
            {"time": 1.0, "gpu_index": 0, "used_mib": 100, "free_mib": 900, "total_mib": 1000},
            {"time": 1.0, "gpu_index": 1, "used_mib": 200, "free_mib": 800, "total_mib": 1000},
            {"time": 2.0, "gpu_index": 0, "used_mib": 350, "free_mib": 650, "total_mib": 1000},
            {"time": 2.0, "gpu_index": 1, "used_mib": 430, "free_mib": 570, "total_mib": 1000},
            {"time": 3.0, "gpu_index": 0, "used_mib": 300, "free_mib": 700, "total_mib": 1000},
            {"time": 3.0, "gpu_index": 1, "used_mib": 400, "free_mib": 600, "total_mib": 1000},
        ]
        summary = probe.summarize_gpu_window(samples, 1.5, 3.0)
        self.assertEqual(summary["0"]["baseline_used_mib"], 100)
        self.assertEqual(summary["0"]["peak_used_mib"], 350)
        self.assertEqual(summary["0"]["minimum_free_mib"], 650)
        self.assertEqual(summary["0"]["peak_delta_used_mib"], 250)
        self.assertEqual(summary["1"]["peak_delta_used_mib"], 230)

    def test_missing_gpu_baseline_fails_closed(self):
        samples = [{"time": 2.0, "gpu_index": 0, "used_mib": 350, "free_mib": 650, "total_mib": 1000}]
        with self.assertRaisesRegex(RuntimeError, "baseline"):
            probe.summarize_gpu_window(samples, 1.5, 3.0)


class PreparedInputTests(unittest.TestCase):
    @staticmethod
    def case(case_id, image_count=0):
        ids = [101]
        media = []
        if image_count:
            for _ in range(image_count):
                ids.extend([248053, 248056, 248054])
                media.append("data:image/png;base64,aGVsbG8=")
        return {
            "id": case_id, "ids": ids, "media": media,
            "target": {"seed": 7, "completion_tokens": 64},
            "temperature": 0.25,
        }

    def test_selection_by_case_id_and_image_count(self):
        doc = {"schema": "sglang-prepared-v1", "cases": [self.case("t"), self.case("i1", 1), self.case("i3", 3)]}
        self.assertEqual([cid for cid, _ in probe.select_cases(doc, case_ids=["i3"])], ["i3"])
        selected = probe.select_cases(doc, image_counts=[1, 3])
        self.assertEqual([cid for cid, _ in selected], ["i1", "i3"])
        with self.assertRaisesRegex(ValueError, "not found"):
            probe.select_cases(doc, case_ids=["missing"])

    def test_payload_compacts_ids_keeps_media_and_limits_tokens(self):
        case = self.case("pic", 1)
        payload = probe.build_generate_payload(case, 8, "fixed-rid")
        self.assertEqual(payload["input_ids"], [101, 248053, 248056, 248054])
        self.assertEqual(payload["image_data"], case["media"])
        self.assertEqual(payload["sampling_params"]["max_new_tokens"], 8)
        self.assertEqual(payload["sampling_params"]["sampling_seed"], 7)
        self.assertEqual(payload["rid"], "fixed-rid")
        with self.assertRaisesRegex(ValueError, "must be 1 or 8"):
            probe.build_generate_payload(case, 2)

    def test_quick_hot_schema_accepts_rendered_and_compact_ids(self):
        case = {
            "id": "hot", "rendered_ids": [4, 248053, 248056, 248056, 248054],
            "compact_prompt_ids": [4, 248053, 248056, 248054],
            "images": ["data:image/png;base64,aGVsbG8="], "image_count": 1,
            "target": {"seed": 9},
        }
        doc = {"schema": "sglang.quick_hot_prepared.v1", "cases": [case]}
        selected = probe.select_cases(doc, image_counts=[1])
        self.assertEqual(selected[0][0], "hot")
        payload = probe.build_generate_payload(case, 1)
        self.assertEqual(payload["input_ids"], case["compact_prompt_ids"])


if __name__ == "__main__":
    unittest.main()
