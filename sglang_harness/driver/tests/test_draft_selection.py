import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1] / "vendor"
ARCHIVE = (
    Path(os.environ["SGLANG_PHASE2_ARCHIVE"])
    if os.environ.get("SGLANG_PHASE2_ARCHIVE")
    else None
)


def _require_archive() -> Path:
    if ARCHIVE is None or not ARCHIVE.is_file():
        pytest.skip("Set SGLANG_PHASE2_ARCHIVE to run frozen archive patch checks")
    return ARCHIVE


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selection = load("draft_selection", ROOT / "draft_selection.py")
installer = load("draft_selection_installer", ROOT / "apply_draft_selection_patch.py")


def _shard(rank):
    org_ranges = [(0, 2), (2, 4), (4, 6), (6, 7)]
    added_ranges = [(7, 8), (8, 9), (9, 10), (10, 10)]
    org_start, org_end = org_ranges[rank]
    added_start, added_end = added_ranges[rank]
    return SimpleNamespace(
        org_vocab_start_index=org_start,
        org_vocab_end_index=org_end,
        num_org_elements=org_end - org_start,
        num_org_elements_padded=2,
        added_vocab_start_index=added_start,
        added_vocab_end_index=added_end,
        num_added_elements=added_end - added_start,
        num_added_elements_padded=1,
    )


def _local_logits():
    nan = float("nan")
    neg_inf = float("-inf")
    return [
        torch.tensor([[1.0, 5.0, 2.0], [nan, nan, nan], [neg_inf, neg_inf, neg_inf]]),
        torch.tensor([[5.0, 0.0, 5.0], [nan, neg_inf, neg_inf], [neg_inf, neg_inf, neg_inf]]),
        torch.tensor([[4.0, 5.0, 5.0], [neg_inf, neg_inf, nan], [neg_inf, neg_inf, neg_inf]]),
        # The last two columns are padded. Their high scores must not win.
        torch.tensor([[5.0, 500.0, 600.0], [nan, 700.0, 800.0], [neg_inf, 900.0, 1000.0]]),
    ]


class FakeGroup:
    world_size = 4

    def __init__(self, rank, values_by_rank, ids_by_rank):
        self.rank = rank
        self.values_by_rank = values_by_rank
        self.ids_by_rank = ids_by_rank
        self.calls = 0

    def all_gather_into_tensor(self, output, local):
        candidates = self.values_by_rank if self.calls == 0 else self.ids_by_rank
        values = list(candidates)
        values[self.rank] = local.clone()
        output.copy_(torch.cat(values))
        self.calls += 1


class DiagnosticHead:
    weight = torch.empty((3, 2))
    shard_indices = _shard(0)
    num_embeddings_padded = 12
    org_vocab_size_padded = 8
    num_embeddings = 10
    org_vocab_size = 7

    def _get_indices(
        self, total_padded, org_padded, total_vocab, org_vocab, rank, world_size
    ):
        assert (total_padded, org_padded, total_vocab, org_vocab, world_size) == (
            12, 8, 10, 7, 4
        )
        return _shard(rank)


class DiagnosticGroup:
    world_size = 4

    def __init__(self, rank, logits_by_rank, nan_policy):
        self.rank = rank
        self.logits_by_rank = logits_by_rank
        self.candidates = [
            selection._local_candidates(
                logits,
                selection.local_vocab_token_ids(
                    SimpleNamespace(shard_indices=_shard(i)), 3, torch.device("cpu")
                ),
                nan_policy=nan_policy,
            )
            for i, logits in enumerate(logits_by_rank)
        ]
        self.calls = 0

    def all_gather_into_tensor(self, output, local):
        if self.calls == 0:
            pieces = [item[0] for item in self.candidates]
        elif self.calls == 1:
            pieces = [item[1] for item in self.candidates]
        else:
            pieces = [item.reshape(-1) for item in self.logits_by_rank]
        pieces[self.rank] = local.reshape(-1).clone()
        output.copy_(torch.cat(pieces))
        self.calls += 1


def test_local_top1_matches_full_argmax_with_ties_padding_and_nan():
    logits_by_rank = _local_logits()
    ids_by_rank = [
        selection.local_vocab_token_ids(
            SimpleNamespace(shard_indices=_shard(rank)), 3, torch.device("cpu")
        )
        for rank in range(4)
    ]
    local_candidates = [
        selection._local_candidates(logits, ids)
        for logits, ids in zip(logits_by_rank, ids_by_rank)
    ]
    values_by_rank = [candidate[0] for candidate in local_candidates]
    ids_by_rank_candidates = [candidate[1] for candidate in local_candidates]

    full = torch.full((3, 10), -torch.inf)
    for logits, ids in zip(logits_by_rank, ids_by_rank):
        safe = torch.where(torch.isnan(logits), -1.0e30, logits)
        for column, token_id in enumerate(ids.tolist()):
            if token_id >= 0:
                full[:, token_id] = safe[:, column]
    expected = full.argmax(dim=1)
    assert expected.tolist() == [1, 0, 0]

    for rank in range(4):
        head = SimpleNamespace(
            weight=torch.empty((3, 2)), shard_indices=_shard(rank)
        )
        group = FakeGroup(rank, values_by_rank, ids_by_rank_candidates)
        selector = selection.DraftLocalTop1Selector(
            head, group, max_rows=3, device=torch.device("cpu")
        )
        actual = selector.select(logits_by_rank[rank]).flatten()
        assert torch.equal(actual, expected)
        assert group.calls == 2


def test_diagnostic_forward_and_extend_keep_their_nan_contracts():
    # BF16 creates exact score ties. The final rank has padded vocabulary
    # columns with larger values, so the global mapping must mask them.
    logits_by_rank = [
        torch.tensor([[1, 5, 2], [0, float("nan"), 2], [-float("inf")] * 3], dtype=torch.bfloat16),
        torch.tensor([[5, 0, 5], [2, 3, 4], [-float("inf")] * 3], dtype=torch.bfloat16),
        torch.tensor([[4, 5, 5], [1, 0, 2], [-float("inf")] * 3], dtype=torch.bfloat16),
        torch.tensor([[5, 500, 600], [5, 700, 800], [-float("inf"), 900, 1000]], dtype=torch.bfloat16),
    ]
    ids = [
        selection.local_vocab_token_ids(
            SimpleNamespace(shard_indices=_shard(rank)), 3, torch.device("cpu")
        )
        for rank in range(4)
    ]
    rank_ids, order, ordered_ids, padded_columns = selection._all_rank_vocab_layout(
        DiagnosticHead(), 4, 3, torch.device("cpu")
    )
    assert ordered_ids.tolist() == list(range(10))
    flat_rank_ids = [token for row in rank_ids.tolist() for token in row]
    assert [flat_rank_ids[column] for column in order.tolist()] == list(range(10))
    assert len(padded_columns) == 2

    forward_group = DiagnosticGroup(0, logits_by_rank, "sanitize")
    forward_selector = selection.DraftLocalTop1Selector(
        DiagnosticHead(), forward_group, 3, torch.device("cpu"), diagnostic=True
    )
    forward_ids = forward_selector.select(logits_by_rank[0], compare=True).flatten()
    forward_full = torch.full((3, 10), -torch.inf, dtype=torch.float32)
    for shard_logits, shard_ids in zip(logits_by_rank, ids):
        safe = torch.where(shard_logits.isnan(), -1.0e30, shard_logits.float())
        for column, token_id in enumerate(shard_ids.tolist()):
            if token_id >= 0:
                forward_full[:, token_id] = safe[:, column]
    assert torch.equal(forward_ids, forward_full.argmax(dim=1))
    forward_metrics = forward_selector.drain_diagnostic_counts()
    assert forward_metrics["forward_rows"] == 3
    assert forward_metrics["forward_mismatches"] == 0
    assert forward_metrics["forward_tie_rows"] == 2
    assert forward_metrics["forward_nan_rows"] == 1
    assert forward_metrics["forward_negative_inf_rows"] == 1
    assert forward_metrics["forward_padded_rows"] == 3
    assert forward_metrics["forward_padded_competition_rows"] == 3
    direct_forward = selection._diagnostic_metrics(
        torch.stack(logits_by_rank),
        rank_ids,
        order,
        ordered_ids,
        padded_columns,
        forward_ids,
        nan_policy="sanitize",
    )
    assert direct_forward[-1].tolist() == forward_full.argmax(dim=1).tolist()

    extend_group = DiagnosticGroup(0, logits_by_rank, "raw")
    extend_selector = selection.DraftLocalTop1Selector(
        DiagnosticHead(), extend_group, 3, torch.device("cpu"), diagnostic=True
    )
    extend_selector.observe_extend(logits_by_rank[0])
    extend_metrics = extend_selector.drain_diagnostic_counts()
    extend_full = torch.full((3, 10), -torch.inf, dtype=torch.bfloat16)
    for shard_logits, shard_ids in zip(logits_by_rank, ids):
        for column, token_id in enumerate(shard_ids.tolist()):
            if token_id >= 0:
                extend_full[:, token_id] = shard_logits[:, column]
    assert extend_metrics["extend_mismatches"] == 0
    assert extend_metrics["extend_nan_rows"] == 1
    direct_extend = selection._diagnostic_metrics(
        torch.stack(logits_by_rank),
        rank_ids,
        order,
        ordered_ids,
        padded_columns,
        torch.tensor([1, 1, 0]),
        nan_policy="raw",
    )
    assert direct_extend[-1].tolist() == extend_full.argmax(dim=1).tolist()
    assert torch.equal(
        torch.tensor([1, 1, 0]), extend_full.argmax(dim=1).to(torch.int64)
    )


def test_diagnostic_records_first_exact_mismatch():
    logits_by_rank = [
        torch.tensor([[1.0, 2.0, 0.0]]) if rank == 0 else torch.tensor([[0.0, 0.0, 0.0]])
        for rank in range(4)
    ]
    group = DiagnosticGroup(0, logits_by_rank, "sanitize")
    group.calls = 2
    selector = selection.DraftLocalTop1Selector(
        DiagnosticHead(), group, 1, torch.device("cpu"), diagnostic=True
    )
    selector._record_comparison(
        logits_by_rank[0], torch.tensor([9]), "forward", "sanitize"
    )
    metrics = selector.drain_diagnostic_counts()
    assert metrics["forward_mismatches"] == 1
    assert metrics["first_forward_mismatch"] == {
        "call": 1,
        "row": 0,
        "selected_id": 9,
        "expected_id": 1,
    }


def test_diagnostic_comparison_does_not_convert_device_scalar_to_python_index():
    logits_by_rank = [
        torch.tensor([[1.0, 2.0, 0.0]]) if rank == 0 else torch.tensor([[0.0, 0.0, 0.0]])
        for rank in range(4)
    ]
    group = DiagnosticGroup(0, logits_by_rank, "sanitize")
    group.calls = 2
    selector = selection.DraftLocalTop1Selector(
        DiagnosticHead(), group, 1, torch.device("cpu"), diagnostic=True
    )
    original_index = torch.Tensor.__index__

    def reject_scalar_index(tensor):
        if tensor.ndim == 0:
            raise AssertionError("zero-dimensional tensor used as a Python index")
        return original_index(tensor)

    torch.Tensor.__index__ = reject_scalar_index
    try:
        selector._record_comparison(
            logits_by_rank[0], torch.tensor([9]), "forward", "sanitize"
        )
    finally:
        torch.Tensor.__index__ = original_index

    metrics = selector.drain_diagnostic_counts()
    assert metrics["forward_calls"] == 1
    assert metrics["forward_rows"] == 1
    assert metrics["forward_mismatches"] == 1
    assert metrics["first_forward_mismatch"] == {
        "call": 1,
        "row": 0,
        "selected_id": 9,
        "expected_id": 1,
    }


def test_diagnostic_reset_drops_capture_counts_before_serving():
    group = DiagnosticGroup(0, _local_logits(), "sanitize")
    selector = selection.DraftLocalTop1Selector(
        DiagnosticHead(), group, 3, torch.device("cpu"), diagnostic=True
    )
    selector._record_comparison(
        _local_logits()[0], torch.tensor([0, 0, 0]), "forward", "sanitize"
    )
    selector.reset_diagnostic_counts()
    metrics = selector.drain_diagnostic_counts()
    assert metrics["forward_rows"] == 0
    assert metrics["forward_calls"] == 0
    assert metrics["forward_mismatches"] == 0
    assert "first_forward_mismatch" not in metrics


def test_forward_sanitize_and_extend_raw_argmax_are_distinct():
    logits = torch.tensor([[0.0, float("nan")]])
    ids = torch.tensor([5, 3], dtype=torch.int64)
    _, forward_id = selection._local_candidates(logits, ids)
    _, extend_id = selection._local_candidates(logits, ids, nan_policy="raw")
    assert forward_id.tolist() == [5]
    assert extend_id.tolist() == [3]


def test_feature_flags_are_independent_and_work_together():
    local_flag = selection.DRAFT_LOCAL_TOP1_ENV
    rows_flag = selection.DRAFT_EXTEND_SELECT_ENV
    cases = [
        ({}, (False, False)),
        ({local_flag: "1"}, (True, False)),
        ({rows_flag: "1"}, (False, True)),
        ({local_flag: "1", rows_flag: "1"}, (True, True)),
    ]
    for environment, expected in cases:
        assert selection.requested_features(environment) == expected


def test_local_top1_graph_execute_counts_decoded_rows():
    with tarfile.open(_require_archive()) as archive:
        source = archive.extractfile(
            "sglang/srt/speculative/eagle_worker_v2.py"
        ).read().decode()
    worker = installer.patch_worker(source)
    execute = worker.index("self.cuda_graph_runner.execute(forward_batch)")
    count = worker.index('rows=len(batch.seq_lens) * n_inner', execute)
    eager_fallback = worker.index("self.draft_forward(forward_batch)", execute)
    assert "feature_count(" in worker[execute:count]
    assert '"draft_local_top1"' in worker[execute:count]
    assert "if self.draft_local_top1_enabled and n_inner:" in worker[execute:count]
    assert "calls=n_inner" in worker[count:eager_fallback]
    assert execute < count < eager_fallback


def test_diagnostic_counter_reset_runs_after_capture_and_before_serving():
    with tarfile.open(_require_archive()) as archive:
        source = archive.extractfile(
            "sglang/srt/speculative/eagle_worker_v2.py"
        ).read().decode()
    worker = installer.patch_worker(source)
    capture_end = worker.index("self.cuda_graph_runner_for_draft_extend =")
    reset = worker.index("reset_diagnostic_counts()")
    serve = worker.index("    def draft(self, batch: ScheduleBatch):")
    assert capture_end < reset < serve
    assert "if self.draft_local_top1_diagnostic_enabled:" in worker[reset - 100 : reset]
    assert "get_tp_group().all_gather_into_tensor(statuses, status)" in worker
    assert "setup_consensus=True" in worker
    assert "capture_warmup_excluded=True" in worker
    assert "real_calls=(n_inner if not batch.forward_mode.is_idle() else 0)" in worker
    assert "real_calls=(0 if batch.forward_mode.is_idle() else 1)" in worker


def test_diagnostic_counter_reports_real_calls_separately_from_graph_rows():
    name = "draft_local_top1_diagnostic"
    selection._features[name] = {"calls": 0, "rows": 0}

    class FakeSelector:
        def drain_diagnostic_counts(self):
            return {
                "forward_rows": 12,
                "extend_rows": 4,
                "forward_calls": 3,
                "extend_calls": 1,
                "forward_mismatches": 0,
                "extend_mismatches": 0,
            }

    try:
        selection.report_draft_local_top1_diagnostic(
            FakeSelector(), real_calls=2, real_rows=5
        )
        counts = selection._features[name]
        assert counts["calls"] == 4
        assert counts["rows"] == 16
        assert counts["real_calls"] == 2
        assert counts["real_rows"] == 5
        assert counts["forward_rows"] == 12
        assert counts["extend_rows"] == 4
    finally:
        selection._features.pop(name, None)


def test_minute_report_includes_served_calls_and_mismatch_counts(monkeypatch, capsys):
    name = "draft_local_top1_diagnostic"
    counts = dict(calls=1200, rows=9600, real_calls=1100, real_rows=1200,
                  forward_mismatches=0, extend_mismatches=0)
    monkeypatch.setattr(selection, "_features", {name: counts})
    monkeypatch.setattr(selection.os, "getpid", lambda: 17)
    sleeps = iter([None])

    def one_interval(seconds):
        assert seconds == 60
        next(sleeps)

    monkeypatch.setattr(selection.time, "sleep", one_interval)
    try:
        selection._report_counts()
    except StopIteration:
        pass
    line = capsys.readouterr().out.strip()
    prefix = "SGLANG_FEATURE_COUNT " + name + " "
    assert line.startswith(prefix)
    assert json.loads(line[len(prefix):]) == dict(counts, pid=17)


def test_eager_and_graph_row_selection_match_full_head():
    torch.manual_seed(41)
    hidden = torch.randn(12, 5)
    weight = torch.randn(9, 5)
    select_index = torch.tensor([1, 4, 8])
    eager = F.linear(hidden[select_index], weight)
    full = F.linear(hidden, weight)[select_index]
    torch.testing.assert_close(eager, full)

    # Match the graph runner's persistent default indices and replay copy.
    default = torch.arange(4) * 3 + 2
    replay_index = default.clone()
    replay_index[:3].copy_(select_index)
    graph_output = F.linear(hidden, weight)[replay_index]
    assert graph_output.shape == (4, 9)
    torch.testing.assert_close(graph_output[:3], eager)


def test_installer_is_idempotent_and_keeps_prefill_and_target_paths():
    patched = {}
    with tarfile.open(_require_archive()) as archive:
        for relative, patcher in installer.PATCHERS.items():
            original = archive.extractfile("sglang/srt/" + relative).read().decode()
            updated = patcher(original)
            ast.parse(updated)
            assert patcher(updated) == updated
            patched[relative] = updated

    logits = patched["layers/logits_processor.py"]
    assert "logits_metadata.forward_mode.is_decode_or_idle()" in logits
    worker = patched["speculative/eagle_worker_v2.py"]
    assert "requested_features(_selection_os.environ)" in worker
    assert 'if self.draft_local_top1_enabled:' in worker
    assert '"draft_local_top1", self.draft_local_top1_enabled' in worker
    assert '"draft_extend_select_before_head",' in worker
    assert '"draft_local_top1_diagnostic"' in worker
    assert "report_draft_local_top1_diagnostic" in worker
    assert "diagnostic_requested" in worker
    assert "reset_diagnostic_counts()" in worker
    assert selection.DRAFT_LOCAL_TOP1_ENV == "SGLANG_DRAFT_LOCAL_TOP1"
    assert (
        selection.DRAFT_LOCAL_TOP1_DIAGNOSTIC_ENV
        == "SGLANG_DRAFT_LOCAL_TOP1_DIAGNOSTIC"
    )
    assert (
        selection.DRAFT_EXTEND_SELECT_ENV
        == "SGLANG_DRAFT_EXTEND_SELECT_BEFORE_HEAD"
    )
    graph = patched["speculative/eagle_draft_extend_cuda_graph_runner.py"]
    assert "self.select_index_default = select_index.clone()" in graph
    assert "forward_batch.spec_info.select_index = buffers.select_index[:bs]" in graph
    mtp = patched["models/qwen4_exp_mtp.py"]
    assert "_draft_local_top1_selector = None" in mtp
    assert "_draft_local_top1_diagnostic = None" in mtp
    assert "diagnostic.observe_forward" in logits
    assert "diagnostic.observe_extend" in logits
    assert "models/qwen4_exp.py" not in patched


def test_cli_accepts_runtime_root_and_site_packages(tmp_path, monkeypatch, capsys):
    runtime_root = tmp_path / "runtime"
    site_packages = runtime_root / "site-packages"
    runtime_srt = site_packages / "sglang/srt"
    with tarfile.open(_require_archive()) as archive:
        for relative in installer.PATCHERS:
            member = archive.extractfile("sglang/srt/" + relative)
            target = runtime_srt / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(member.read())

    monkeypatch.setattr(
        sys,
        "argv",
        ["apply_draft_selection_patch.py", "--runtime-root", str(runtime_root)],
    )
    assert installer.main() == 0
    first_run = capsys.readouterr().out
    assert "changed=true" in first_run

    monkeypatch.setattr(
        sys,
        "argv",
        ["apply_draft_selection_patch.py", "--runtime-root", str(site_packages)],
    )
    assert installer.main() == 0
    second_run = capsys.readouterr().out
    assert "changed=false" in second_run
