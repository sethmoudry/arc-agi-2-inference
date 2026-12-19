"""Test the complete patch sequence on the small frozen source subset."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("portable_install", ROOT / "src/install.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*.py")}


def test_check_mode_keeps_input_unchanged(tmp_path):
    runtime = tmp_path / "runtime"
    shutil.copytree(ROOT / "src/base", runtime)
    before = hashes(runtime)
    report = installer.install(runtime)
    assert report["status"] == "reference_match"
    assert [s["name"] for s in report["stages"]] == ["rebased_port", "reload_stride", "host_capacity"]
    assert hashes(runtime) == before


def test_full_install_and_repeat_match_proven_source(tmp_path):
    runtime = tmp_path / "runtime"
    shutil.copytree(ROOT / "src/base", runtime)
    report = installer.install(runtime, apply=True)
    assert report["status"] == "reference_match"
    assert hashes(runtime) == hashes(ROOT / "src/final")
    before = hashes(runtime)
    assert installer.install(runtime, apply=True)["status"] == "already_installed"
    assert hashes(runtime) == before


def test_conflict_prints_warning_and_reports_manual_merge(tmp_path):
    runtime = tmp_path / "runtime"
    shutil.copytree(ROOT / "src/base", runtime)
    path = runtime / "vllm/v1/core/sched/scheduler.py"
    path.write_text("# incompatible local scheduler\n")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        report = installer.install(runtime, apply=True)
    assert "WARNING:" in output.getvalue()
    assert report["status"] == "review_needed"
    assert report["stages"][0]["status"] == "manual_merge"
    assert path.read_text() == "# incompatible local scheduler\n"


def test_each_patch_has_the_expected_scope():
    meta = json.loads((ROOT / "src/source_map.json").read_text())
    assert [len(s["files"]) for s in meta["stages"]] == [13, 1, 2]
    worker = "vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py"
    assert meta["stages"][1]["files"][0]["path"] == worker
    assert meta["final_files"][worker]["sha256"] == "1de1186064c6c4e04da6bafaf007d26d9bd970618f7bb9f7cc915352a5790385"
