"""Exercise both real patch manifests against exact runtime source preimages."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


COMPACT = Path(__file__).resolve().parents[1]
HARNESS = COMPACT.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ProductionStackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.installer = load_module("compact_production_installer", COMPACT / "install.py")
        cls.pair = load_module("pair_production_installer", HARNESS / "pair_split/install.py")
        cls.pair_manifest_path = HARNESS / "pair_split/patch/manifest.json"
        cls.pair_manifest = json.loads(cls.pair_manifest_path.read_bytes())
        cls.compact_manifest = json.loads((COMPACT / "patch/manifest.json").read_bytes())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="compact-production-")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.runtime = root / "site"
        self.state = root / "compact-state"
        self.pair_state = root / "pair-state"
        self.runtime.mkdir()
        receipt = json.loads((COMPACT / "tests/fixtures/runtime_base/receipt.json").read_bytes())
        for row in receipt["files"]:
            self.copy_pinned(HARNESS / row["source"], row["path"], row["sha256"])
        pair_paths = {row["path"] for row in self.pair_manifest["files"]}
        for row in self.compact_manifest["files"]:
            if row["path"] in pair_paths or row["before_sha256"] is None:
                continue
            self.copy_pinned(COMPACT / "tests/fixtures/base" / row["path"],
                             row["path"], row["before_sha256"])
        for row in self.compact_manifest["dependencies"]:
            self.copy_pinned(COMPACT / "tests/fixtures/dependencies" / row["path"],
                             row["path"], row["sha256"])
        untouched = self.runtime / "sglang_int3/existing_workspace.txt"
        untouched.parent.mkdir()
        untouched.write_bytes(b"preserve the independent workspace\n")
        self.original = self.snapshot()

    def copy_pinned(self, source, relative, expected):
        self.assertEqual(digest(source), expected, relative)
        target = self.runtime / relative
        if target.exists():
            self.assertEqual(digest(target), expected, relative)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def snapshot(self):
        return {p.relative_to(self.runtime).as_posix(): p.read_bytes()
                for p in self.runtime.rglob("*") if p.is_file()}

    def apply(self):
        self.installer.apply(self.runtime, self.state, self.pair_state)

    def verify(self):
        self.installer.verify(self.runtime, self.state, self.pair_state)

    def rollback(self):
        self.installer.rollback(self.runtime, self.state, self.pair_state)

    def apply_pair(self):
        self.pair.apply(self.runtime, self.pair_state, HARNESS / "pair_split/patch",
                        self.pair_manifest_path)

    def test_real_base_apply_verify_idempotence_and_exact_two_stage_rollback(self):
        self.apply()
        self.verify()
        expected = {row["path"]: row["after_sha256"] for row in self.pair_manifest["files"]}
        expected.update({row["path"]: row["after_sha256"] for row in self.compact_manifest["files"]})
        for relative, sha in expected.items():
            self.assertEqual(digest(self.runtime / relative), sha, relative)
        final = self.snapshot()
        self.apply()
        self.verify()
        self.assertEqual(self.snapshot(), final)
        self.rollback()
        self.assertEqual(self.snapshot(), self.original)

    def test_real_already_installed_phase_two_is_adopted_and_both_roll_back(self):
        self.apply_pair()
        self.apply()
        self.verify()
        self.rollback()
        self.assertEqual(self.snapshot(), self.original)

    def test_overlap_preimages_are_exact_phase_two_outputs(self):
        pair = {row["path"]: row for row in self.pair_manifest["files"]}
        overlap = []
        for row in self.compact_manifest["files"]:
            if row["path"] in pair:
                overlap.append(row["path"])
                self.assertEqual(row["before_sha256"], pair[row["path"]]["after_sha256"])
        self.assertEqual(set(overlap), {"sglang/srt/server_args.py",
                                       "sglang/srt/mem_cache/kv_cache_configurator.py"})
        self.assertEqual(self.compact_manifest["composition"]["pair_split_manifest_sha256"],
                         digest(self.pair_manifest_path))

    def test_real_phase_two_drift_rejects_compact_before_any_write(self):
        self.apply_pair()
        path = self.runtime / "sglang/srt/server_args.py"
        path.write_bytes(path.read_bytes() + b"\n# local edit\n")
        before = self.snapshot()
        with self.assertRaises(self.installer.InstallError):
            self.apply()
        self.assertEqual(self.snapshot(), before)

    def test_later_overlay_must_be_reversed_before_combined_rollback(self):
        self.apply()
        path = self.runtime / "sglang/srt/model_executor/model_runner.py"
        path.write_bytes(path.read_bytes() + b"\n# independent later overlay\n")
        before = self.snapshot()
        with self.assertRaises(self.installer.InstallError):
            self.verify()
        with self.assertRaises(self.installer.InstallError):
            self.rollback()
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
