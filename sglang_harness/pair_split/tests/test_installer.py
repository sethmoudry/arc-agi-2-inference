from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import install
import pair_split_driver


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class InstallerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "scratch", prefix="installer-test-")
        self.root = Path(self.temp.name)
        self.runtime = self.root / "site"
        self.state = self.root / "state"
        self.patch = self.root / "patch"
        self.runtime.mkdir()
        (self.patch / "files").mkdir(parents=True)
        self.relative = "sglang/srt/test_module.py"
        self.baseline = b"baseline source\n"
        self.patched = b"patched source\n"
        self.added = b"new source\n"
        self.dependency = b"shared DCP dependency\n"
        target = self.runtime / self.relative
        target.parent.mkdir(parents=True)
        target.write_bytes(self.baseline)
        patch_file = self.patch / "files" / self.relative
        patch_file.parent.mkdir(parents=True)
        patch_file.write_bytes(self.patched)
        added_file = self.patch / "files" / "sglang/srt/new_module.py"
        added_file.parent.mkdir(parents=True, exist_ok=True)
        added_file.write_bytes(self.added)
        dependency_target = self.runtime / "sglang/kernels/ops/attention/dcp_kernels.py"
        dependency_target.parent.mkdir(parents=True)
        dependency_target.write_bytes(self.dependency)
        self.rows = [
            {"path": self.relative, "before_sha256": sha(self.baseline), "after_sha256": sha(self.patched)},
            {"path": "sglang/srt/new_module.py", "before_sha256": None, "after_sha256": sha(self.added)},
        ]
        self.manifest_path = self.patch / "manifest.json"
        self.write_manifest()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_manifest(self) -> None:
        self.manifest_path.write_text(json.dumps({
            "schema_version": 1,
            "component": "pair_split",
            "dependencies": [{
                "path": "sglang/kernels/ops/attention/dcp_kernels.py",
                "sha256": sha(self.dependency),
            }],
            "files": self.rows,
        }, sort_keys=True, indent=2) + "\n")

    def run_apply(self) -> None:
        install.apply(self.runtime, self.state, self.patch, self.manifest_path)

    def test_apply_verify_idempotent_and_exact_rollback(self) -> None:
        self.run_apply()
        self.assertEqual((self.runtime / self.relative).read_bytes(), self.patched)
        self.assertEqual((self.runtime / "sglang/srt/new_module.py").read_bytes(), self.added)
        install.verify(self.runtime, self.manifest_path)
        self.run_apply()
        install.rollback(self.runtime, self.state, self.manifest_path)
        self.assertEqual((self.runtime / self.relative).read_bytes(), self.baseline)
        self.assertFalse((self.runtime / "sglang/srt/new_module.py").exists())
        self.assertFalse((self.state / "pair-split-install-receipt.json").exists())

    def test_mixed_runtime_without_receipt_fails_before_any_change(self) -> None:
        (self.runtime / self.relative).write_bytes(self.patched)
        with self.assertRaises(install.InstallError):
            self.run_apply()
        self.assertFalse((self.runtime / "sglang/srt/new_module.py").exists())
        self.assertFalse((self.state / "pair-split-install-receipt.json").exists())

    def test_runtime_drift_fails_before_any_change(self) -> None:
        (self.runtime / self.relative).write_bytes(b"local edit\n")
        with self.assertRaises(install.InstallError):
            self.run_apply()
        self.assertFalse((self.runtime / "sglang/srt/new_module.py").exists())

    def test_patch_payload_hash_mismatch_fails_before_any_change(self) -> None:
        (self.patch / "files" / self.relative).write_bytes(b"unexpected patch\n")
        with self.assertRaises(install.InstallError):
            self.run_apply()
        self.assertEqual((self.runtime / self.relative).read_bytes(), self.baseline)

    def test_dependency_hash_mismatch_fails_before_any_change(self) -> None:
        (self.runtime / "sglang/kernels/ops/attention/dcp_kernels.py").write_bytes(b"changed dependency\n")
        with self.assertRaises(install.InstallError):
            self.run_apply()
        self.assertEqual((self.runtime / self.relative).read_bytes(), self.baseline)
        self.assertFalse((self.runtime / "sglang/srt/new_module.py").exists())

    def test_rollback_checks_every_after_hash_before_mutation(self) -> None:
        self.run_apply()
        (self.runtime / self.relative).write_bytes(b"runtime edit\n")
        with self.assertRaises(install.InstallError):
            install.rollback(self.runtime, self.state, self.manifest_path)
        self.assertEqual((self.runtime / "sglang/srt/new_module.py").read_bytes(), self.added)

    def test_rollback_recovers_interrupted_atomic_apply_with_valid_receipt(self) -> None:
        self.run_apply()
        (self.runtime / self.relative).write_bytes(self.baseline)
        (self.runtime / "sglang/srt/new_module.py").unlink()
        install.rollback(self.runtime, self.state, self.manifest_path)
        self.assertEqual((self.runtime / self.relative).read_bytes(), self.baseline)

    def test_state_directory_inside_runtime_is_rejected_without_creation(self) -> None:
        unsafe_state = self.runtime / "pair_split-state"
        with self.assertRaises(install.InstallError):
            install.apply(self.runtime, unsafe_state, self.patch, self.manifest_path)
        self.assertFalse(unsafe_state.exists())

    def test_archive_is_deterministic_and_contains_only_minimal_cpu_baseline(self) -> None:
        package_root = self.root / "package-src"
        for directory in ("tests/fixtures/base/sglang/srt", "patch/files/sglang/srt"):
            (package_root / directory).mkdir(parents=True, exist_ok=True)
        for name in ("install.py", "pair_split_driver.py", "requirements-cpu.txt"):
            path = package_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture\n")
        (package_root / "tests/test_installer.py").write_text("# fixture\n")
        fixture = package_root / "tests/fixtures/base/sglang/srt/server_args.py"
        fixture.write_text("# sealed CPU source fixture\n")
        (package_root / "patch/manifest.json").write_bytes(self.manifest_path.read_bytes())
        for row in self.rows:
            path = package_root / "patch/files" / row["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((self.patch / "files" / row["path"]).read_bytes())
        first = self.root / "package-a.zip"
        second = self.root / "package-b.zip"
        original_root = pair_split_driver.ROOT
        try:
            pair_split_driver.ROOT = package_root
            pair_split_driver.build_archive(first)
            pair_split_driver.build_archive(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as archive:
                names = set(archive.namelist())
            self.assertIn("pair_split_driver.py", names)
            self.assertIn("tests/test_installer.py", names)
            self.assertIn("tests/fixtures/base/sglang/srt/server_args.py", names)
            self.assertIn("patch/manifest.json", names)
        finally:
            pair_split_driver.ROOT = original_root

    def test_patch_manifest_uses_canonical_component_schemas(self) -> None:
        manifest = pair_split_driver.verify_manifest()
        self.assertEqual(manifest["component"], "pair_split")
        self.assertEqual(manifest["runtime_composition"]["source_component"], "runtime")
        self.assertEqual(
            manifest["runtime_composition"]["runtime_patch_set"]["schema"],
            "sglang-runtime-patches-v1",
        )
        self.assertEqual(
            manifest["runtime_composition"]["runtime_overlay"]["schema"],
            "sglang-kernel-v3-upgrade-v1",
        )

    def test_installer_has_no_torch_or_sglang_import(self) -> None:
        source = (ROOT / "install.py").read_text()
        self.assertNotIn("import torch", source)
        self.assertNotIn("import sglang", source)

    def test_rejects_path_traversal(self) -> None:
        self.rows[0]["path"] = "../outside.py"
        self.write_manifest()
        with self.assertRaises(install.InstallError):
            self.run_apply()


if __name__ == "__main__":
    unittest.main()
