from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from compact_mamba import install as stack_install
from pair_split import install as component_install


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ComposedInstallerTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = Path(__file__).resolve().parents[1] / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch, prefix="installer-")
        self.root = Path(self.temp.name)
        self.runtime = self.root / "site"
        self.pair_patch = self.root / "pair-patch"
        self.compact_patch = self.root / "compact-patch"
        self.pair_state = self.root / "pair-state"
        self.compact_state = self.root / "compact-state"
        self.runtime.mkdir()
        for patch in (self.pair_patch, self.compact_patch):
            (patch / "files").mkdir(parents=True)

        self.shared = "sglang/srt/server_args.py"
        self.pair_added = "sglang/srt/pair_helper.py"
        self.compact_added = "sglang/srt/compact_helper.py"
        self.dependency_path = "sglang/srt/unchanged.py"
        self.base_shared = b"base server args\n"
        self.pair_shared = b"phase two server args\n"
        self.final_shared = b"compact server args\n"
        self.pair_new = b"phase two helper\n"
        self.final_pair_new = b"compact-adjusted phase two helper\n"
        self.compact_new = b"compact helper\n"
        self.dependency = b"unchanged dependency\n"
        self._write_runtime(self.shared, self.base_shared)
        self._write_runtime(self.dependency_path, self.dependency)
        self._write_patch(self.pair_patch, self.shared, self.pair_shared)
        self._write_patch(self.pair_patch, self.pair_added, self.pair_new)
        self._write_patch(self.compact_patch, self.shared, self.final_shared)
        self._write_patch(self.compact_patch, self.pair_added, self.final_pair_new)
        self._write_patch(self.compact_patch, self.compact_added, self.compact_new)

        self.pair_manifest = self.pair_patch / "manifest.json"
        self.compact_manifest = self.compact_patch / "manifest.json"
        pair_data = {
            "schema_version": 1,
            "component": "pair_split",
            "dependencies": [{
                "path": self.dependency_path,
                "sha256": digest(self.dependency),
            }],
            "files": [
                {
                    "path": self.shared,
                    "before_sha256": digest(self.base_shared),
                    "after_sha256": digest(self.pair_shared),
                },
                {
                    "path": self.pair_added,
                    "before_sha256": None,
                    "after_sha256": digest(self.pair_new),
                },
            ],
        }
        self.pair_manifest.write_text(json.dumps(pair_data, sort_keys=True, indent=2) + "\n")
        pair_manifest_sha = digest(self.pair_manifest.read_bytes())
        compact_data = {
            "schema_version": 1,
            "component": "compact_mamba",
            "composition": {"pair_split_manifest_sha256": pair_manifest_sha},
            "dependencies": [{
                "path": self.dependency_path,
                "sha256": digest(self.dependency),
            }],
            "files": [
                {
                    "path": self.shared,
                    "before_sha256": digest(self.pair_shared),
                    "after_sha256": digest(self.final_shared),
                },
                {
                    "path": self.pair_added,
                    "before_sha256": digest(self.pair_new),
                    "after_sha256": digest(self.final_pair_new),
                },
                {
                    "path": self.compact_added,
                    "before_sha256": None,
                    "after_sha256": digest(self.compact_new),
                },
            ],
        }
        self.compact_manifest.write_text(json.dumps(compact_data, sort_keys=True, indent=2) + "\n")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write_runtime(self, relative: str, data: bytes) -> None:
        path = self.runtime / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    @staticmethod
    def _write_patch(root: Path, relative: str, data: bytes) -> None:
        path = root / "files" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def apply_stack(self) -> None:
        stack_install.apply(
            self.runtime,
            self.compact_state,
            self.pair_state,
            pair_patch_root=self.pair_patch,
            pair_manifest_path=self.pair_manifest,
            compact_patch_root=self.compact_patch,
            compact_manifest_path=self.compact_manifest,
        )

    def verify_stack(self) -> None:
        stack_install.verify(
            self.runtime,
            self.compact_state,
            self.pair_state,
            pair_patch_root=self.pair_patch,
            pair_manifest_path=self.pair_manifest,
            compact_patch_root=self.compact_patch,
            compact_manifest_path=self.compact_manifest,
        )

    def rollback_stack(self) -> None:
        stack_install.rollback(
            self.runtime,
            self.compact_state,
            self.pair_state,
            pair_patch_root=self.pair_patch,
            pair_manifest_path=self.pair_manifest,
            compact_patch_root=self.compact_patch,
            compact_manifest_path=self.compact_manifest,
        )

    def test_base_to_composed_apply_verify_idempotence_and_exact_rollback(self) -> None:
        self.apply_stack()
        self.assertEqual((self.runtime / self.shared).read_bytes(), self.final_shared)
        self.assertEqual((self.runtime / self.pair_added).read_bytes(), self.final_pair_new)
        self.assertEqual((self.runtime / self.compact_added).read_bytes(), self.compact_new)
        self.verify_stack()
        self.apply_stack()
        self.rollback_stack()
        self.assertEqual((self.runtime / self.shared).read_bytes(), self.base_shared)
        self.assertEqual((self.runtime / self.dependency_path).read_bytes(), self.dependency)
        self.assertFalse((self.runtime / self.pair_added).exists())
        self.assertFalse((self.runtime / self.compact_added).exists())

    def test_existing_phase_two_receipt_is_supported_and_both_stages_roll_back(self) -> None:
        component_install.apply(
            self.runtime, self.pair_state, self.pair_patch, self.pair_manifest
        )
        self.apply_stack()
        self.verify_stack()
        self.rollback_stack()
        self.assertEqual((self.runtime / self.shared).read_bytes(), self.base_shared)
        self.assertFalse((self.runtime / self.pair_added).exists())

    def test_later_stage_mismatch_fails_before_phase_two_writes(self) -> None:
        self._write_runtime(self.compact_added, b"unexpected local file\n")
        with self.assertRaises(stack_install.InstallError):
            self.apply_stack()
        self.assertEqual((self.runtime / self.shared).read_bytes(), self.base_shared)
        self.assertFalse((self.runtime / self.pair_added).exists())
        self.assertFalse((self.pair_state / "pair-split-install-receipt.json").exists())

    def test_rollback_tamper_rejects_before_either_stage_changes(self) -> None:
        self.apply_stack()
        self._write_runtime(self.shared, b"operator edit\n")
        with self.assertRaises(stack_install.InstallError):
            self.rollback_stack()
        self.assertEqual((self.runtime / self.pair_added).read_bytes(), self.final_pair_new)
        self.assertEqual((self.runtime / self.compact_added).read_bytes(), self.compact_new)

    def test_final_verify_failure_compensates_new_pair_and_compact_stages(self) -> None:
        with mock.patch.object(
            stack_install, "verify", side_effect=stack_install.InstallError("verify failed")
        ):
            with self.assertRaisesRegex(stack_install.InstallError, "verify failed"):
                self.apply_stack()
        self.assertEqual((self.runtime / self.shared).read_bytes(), self.base_shared)
        self.assertFalse((self.runtime / self.pair_added).exists())
        self.assertFalse((self.runtime / self.compact_added).exists())

    def test_partial_compact_failure_after_file_commit_restores_both_stages(self) -> None:
        original_apply = component_install.apply

        def commit_then_fail(runtime, state, patch, manifest):
            original_apply(runtime, state, patch, manifest)
            data = json.loads(Path(manifest).read_text())
            if data["component"] == "compact_mamba":
                raise stack_install.InstallError("simulated post-commit failure")

        with mock.patch.object(stack_install.backend, "apply", side_effect=commit_then_fail):
            with self.assertRaisesRegex(stack_install.InstallError, "post-commit failure"):
                self.apply_stack()
        self.assertEqual((self.runtime / self.shared).read_bytes(), self.base_shared)
        self.assertFalse((self.runtime / self.pair_added).exists())
        self.assertFalse((self.runtime / self.compact_added).exists())

    def test_failed_compact_stage_keeps_preexisting_phase_two_installed(self) -> None:
        component_install.apply(
            self.runtime, self.pair_state, self.pair_patch, self.pair_manifest
        )
        with mock.patch.object(
            stack_install, "verify", side_effect=stack_install.InstallError("verify failed")
        ):
            with self.assertRaisesRegex(stack_install.InstallError, "verify failed"):
                self.apply_stack()
        self.assertEqual((self.runtime / self.shared).read_bytes(), self.pair_shared)
        self.assertEqual((self.runtime / self.pair_added).read_bytes(), self.pair_new)
        self.assertFalse((self.runtime / self.compact_added).exists())

    def test_wrong_pair_manifest_pin_fails_before_any_write(self) -> None:
        compact_data = json.loads(self.compact_manifest.read_text())
        compact_data["composition"]["pair_split_manifest_sha256"] = "0" * 64
        self.compact_manifest.write_text(json.dumps(compact_data, sort_keys=True, indent=2) + "\n")
        with self.assertRaises(stack_install.InstallError):
            self.apply_stack()
        self.assertEqual((self.runtime / self.shared).read_bytes(), self.base_shared)
        self.assertFalse((self.runtime / self.pair_added).exists())

    def test_canonical_installer_has_no_runtime_imports(self) -> None:
        source = (ROOT / "compact_mamba/install.py").read_text()
        self.assertNotIn("import torch", source)
        self.assertNotIn("import sglang", source)


if __name__ == "__main__":
    unittest.main()
