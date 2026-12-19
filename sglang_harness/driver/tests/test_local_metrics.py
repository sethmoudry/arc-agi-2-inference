import importlib.util
import os
import shutil
import stat
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sglang_local_metrics_test", ROOT / "vendor" / "local_metrics.py")
local_metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(local_metrics)


class LocalMetricsTests(unittest.TestCase):
    def test_disabled_flag_leaves_environment_unchanged(self):
        env = {"SGLANG_LOCAL_METRICS": "0",
               "PROMETHEUS_MULTIPROC_DIR": "/existing/metrics",
               "OTHER": "keep"}
        before = dict(env)

        self.assertIsNone(local_metrics.configure_local_metrics(env))
        self.assertEqual(env, before)

    def test_enabled_flag_uses_unique_private_tmp_directories(self):
        envs = [
            {"SGLANG_LOCAL_METRICS": "1", "OTHER": "keep"},
            {"SGLANG_LOCAL_METRICS": "1", "OTHER": "keep"},
        ]
        directories = []
        try:
            for env in envs:
                directory = local_metrics.configure_local_metrics(env)
                directories.append(directory)
                self.assertEqual(env, {
                    "SGLANG_LOCAL_METRICS": "1",
                    "OTHER": "keep",
                    "PROMETHEUS_MULTIPROC_DIR": directory,
                })
                self.assertEqual(Path(directory).parent, Path("/tmp"))
                self.assertEqual(stat.S_IMODE(os.stat(directory).st_mode), 0o700)

            self.assertNotEqual(directories[0], directories[1])
        finally:
            for directory in directories:
                if directory and os.path.isdir(directory):
                    shutil.rmtree(directory)

    def test_directory_creation_failure_does_not_change_environment(self):
        env = {"SGLANG_LOCAL_METRICS": "1", "OTHER": "keep"}
        before = dict(env)
        with patch.object(local_metrics.tempfile, "mkdtemp",
                          side_effect=OSError("cannot create temp directory")):
            with self.assertRaisesRegex(OSError, "cannot create"):
                local_metrics.configure_local_metrics(env)
        self.assertEqual(env, before)


if __name__ == "__main__":
    unittest.main()
