"""Small runtime helpers for exact draft-token selection."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any

import torch

_logger = logging.getLogger("sglang.draft_selection")
_lock = threading.Lock()
_features: dict[str, dict[str, Any]] = {}
_reporter_started = False

DRAFT_LOCAL_TOP1_ENV = "SGLANG_DRAFT_LOCAL_TOP1"
DRAFT_EXTEND_SELECT_ENV = "SGLANG_DRAFT_EXTEND_SELECT_BEFORE_HEAD"
DRAFT_LOCAL_TOP1_DIAGNOSTIC_ENV = "SGLANG_DRAFT_LOCAL_TOP1_DIAGNOSTIC"


def requested_features(environ: Any) -> tuple[bool, bool]:
    """Return local-top1 and draft-extend requests from independent flags."""
    return (
        environ.get(DRAFT_LOCAL_TOP1_ENV) == "1",
        environ.get(DRAFT_EXTEND_SELECT_ENV) == "1",
    )


def _report_counts() -> None:
    while True:
        time.sleep(60)
        with _lock:
            snapshot = {
                name: dict(item, pid=os.getpid())
                for name, item in _features.items()
            }
        for name, counts in snapshot.items():
            print(
                f"SGLANG_FEATURE_COUNT {name} "
                f"{json.dumps(counts, sort_keys=True, separators=(',', ':'))}",
                flush=True,
            )


def feature_start(name: str, enabled: bool, **details: Any) -> None:
    """Print one boot line and start the shared minute counter."""
    global _reporter_started
    with _lock:
        if name in _features:
            return
        _features[name] = {"calls": 0, "rows": 0}
        if not _reporter_started:
            reporter = threading.Thread(target=_report_counts, daemon=True)
            reporter.start()
            _reporter_started = True
    payload = {"enabled": bool(enabled), **details}
    print(
        f"SGLANG_FEATURE {name} "
        f"{json.dumps(payload, sort_keys=True, separators=(',', ':'))}",
        flush=True,
    )


def feature_count(name: str, rows: int = 0, calls: int = 1) -> None:
    with _lock:
        item = _features.get(name)
        if item is not None:
            item["calls"] += int(calls)
            item["rows"] += int(rows)


def feature_count_metrics(name: str, counts: dict[str, Any]) -> None:
    """Add diagnostic counters while preserving first-mismatch details."""
    with _lock:
        item = _features.get(name)
        if item is None:
            return
        for key, value in counts.items():
            if value is None:
                continue
            if key.startswith("first_"):
                item.setdefault(key, value)
            else:
                item[key] = item.get(key, 0) + int(value)


def report_draft_local_top1_diagnostic(
    selector: Any, *, real_calls: int, real_rows: int
) -> None:
    """Publish served-call counts separately from graph-shaped row counts."""
    counts = selector.drain_diagnostic_counts()
    if counts is None:
        return
    rows = counts.get("forward_rows", 0) + counts.get("extend_rows", 0)
    calls = counts.get("forward_calls", 0) + counts.get("extend_calls", 0)
    feature_count("draft_local_top1_diagnostic", rows=rows, calls=calls)
    feature_count_metrics(
        "draft_local_top1_diagnostic",
        {
            **counts,
            "real_calls": real_calls,
            "real_rows": real_rows,
        },
    )
    mismatches = counts.get("forward_mismatches", 0) + counts.get("extend_mismatches", 0)
    if mismatches:
        _logger.warning(
            "WARN draft local top1 diagnostic found %d ID mismatch(es): %s",
            mismatches,
            {
                key: value
                for key, value in counts.items()
                if key.startswith("first_")
            },
        )


def local_vocab_token_ids(head: Any, width: int, device: torch.device) -> torch.Tensor:
    """Map local head columns to global token IDs; padded columns map to -1."""
    shard = getattr(head, "shard_indices", None)
    if shard is None:
        raise ValueError("lm_head has no shard_indices")
    return torch.tensor(_local_vocab_token_ids_py(shard, width), dtype=torch.int64, device=device)


def _local_vocab_token_ids_py(shard: Any, width: int) -> list[int]:
    """Return a shard's global token IDs without device-side metadata work."""
    token_ids = [-1] * width
    org_count = int(shard.num_org_elements)
    org_padded = int(shard.num_org_elements_padded)
    added_count = int(shard.num_added_elements)
    if org_padded > width or org_padded + int(shard.num_added_elements_padded) > width:
        raise ValueError("head shard mapping exceeds local logits width")
    if org_count:
        token_ids[:org_count] = range(
            int(shard.org_vocab_start_index), int(shard.org_vocab_end_index)
        )
    if added_count:
        token_ids[org_padded : org_padded + added_count] = range(
            int(shard.added_vocab_start_index), int(shard.added_vocab_end_index)
        )
    return token_ids


def _local_candidates(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    nan_policy: str = "sanitize",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each row's score and lowest global ID among equal scores.

    ``sanitize`` matches draft-forward selection. ``raw`` matches the
    ``torch.argmax`` NaN rule used by draft extend.
    """
    if logits.ndim != 2 or token_ids.ndim != 1 or logits.shape[1] != token_ids.numel():
        raise ValueError("draft logits and local token map have incompatible shapes")
    if nan_policy not in ("sanitize", "raw"):
        raise ValueError("draft top1 NaN policy must be sanitize or raw")
    values = logits.float()
    valid = token_ids.view(1, -1) >= 0
    if nan_policy == "sanitize":
        # Keep the production fast path identical to the original selector.
        values = torch.where(torch.isnan(values), -1.0e30, values)
        values = values.masked_fill(~valid, -torch.inf)
        best_values = values.max(dim=1).values
        winners = (values == best_values.view(-1, 1)) & valid
    else:
        nan = torch.isnan(values) & valid
        values = values.masked_fill(~valid, -torch.inf)
        has_nan = nan.any(dim=1)
        best_values = torch.where(
            has_nan,
            torch.full_like(values[:, 0], float("nan")),
            torch.where(nan, -torch.inf, values).max(dim=1).values,
        )
        winners = torch.where(
            has_nan.view(-1, 1),
            nan,
            (values == best_values.view(-1, 1)) & valid,
        )
    best_ids = torch.where(
        winners,
        token_ids.view(1, -1),
        torch.full_like(values, torch.iinfo(torch.int64).max, dtype=torch.int64),
    ).min(dim=1).values
    return best_values, best_ids


def _merge_local_candidates(
    values: torch.Tensor, ids: torch.Tensor, *, nan_policy: str
) -> torch.Tensor:
    """Merge rank-local candidates with full-argmax tie and NaN rules."""
    if nan_policy == "sanitize":
        # Preserve the production merge arithmetic exactly when diagnostics
        # are off. Local sanitized candidates contain no NaNs.
        best_values = values.max(dim=0).values
        return torch.where(
            (values == best_values.view(1, -1)) & (ids >= 0),
            ids,
            torch.full_like(ids, torch.iinfo(torch.int64).max),
        ).min(dim=0).values
    if nan_policy != "raw":
        raise ValueError("draft top1 NaN policy must be sanitize or raw")
    valid = ids >= 0
    nan = torch.isnan(values) & valid
    has_nan = nan.any(dim=0)
    best_values = torch.where(nan, -torch.inf, values).max(dim=0).values
    winners = torch.where(
        has_nan.view(1, -1),
        nan,
        valid & (values == best_values.view(1, -1)),
    )
    return torch.where(
        winners,
        ids,
        torch.full_like(ids, torch.iinfo(torch.int64).max),
    ).min(dim=0).values


def _diagnostic_metrics(
    gathered_logits: torch.Tensor,
    token_ids: torch.Tensor,
    token_order: torch.Tensor,
    ordered_token_ids: torch.Tensor,
    padded_columns: torch.Tensor,
    selected_ids: torch.Tensor,
    *,
    nan_policy: str,
) -> tuple[torch.Tensor, ...]:
    """Compare IDs with torch.argmax over logical global-vocabulary order."""
    if gathered_logits.ndim != 3 or token_ids.ndim != 2:
        raise ValueError("draft diagnostic expects [TP, rows, vocab] logits")
    tp_size, rows, width = gathered_logits.shape
    if token_ids.shape != (tp_size, width) or selected_ids.numel() != rows:
        raise ValueError("draft diagnostic logits, IDs, and output do not match")
    if nan_policy not in ("sanitize", "raw"):
        raise ValueError("draft top1 NaN policy must be sanitize or raw")
    if token_order.ndim != 1 or ordered_token_ids.numel() != token_order.numel():
        raise ValueError("draft diagnostic token order is invalid")

    rank_major = gathered_logits.permute(1, 0, 2).reshape(rows, tp_size * width)
    values = rank_major.index_select(1, token_order)
    nan = torch.isnan(values)
    neg_inf = torch.isneginf(values)
    nan_rows = nan.any(dim=1)
    neg_inf_rows = neg_inf.any(dim=1)
    if nan_policy == "sanitize":
        scored = torch.where(nan, -1.0e30, values.float())
        expected_index = torch.argmax(scored, dim=1)
        best = scored.max(dim=1).values
        tie_rows = (scored == best.view(-1, 1)).sum(dim=1) > 1
    else:
        # Match the raw torch.argmax contract used by draft extend.
        expected_index = torch.argmax(values, dim=1)
        finite_for_ties = torch.where(nan, -torch.inf, values)
        best = finite_for_ties.max(dim=1).values
        finite_ties = (finite_for_ties == best.view(-1, 1)).sum(dim=1) > 1
        nan_ties = nan.sum(dim=1) > 1
        tie_rows = torch.where(nan_rows, nan_ties, finite_ties)
    expected = ordered_token_ids.index_select(0, expected_index)
    mismatch = selected_ids.reshape(-1).to(torch.int64) != expected

    padded_rows = torch.full(
        (rows,), bool(padded_columns.numel()), dtype=torch.bool, device=values.device
    )
    if padded_columns.numel():
        padded_values = rank_major.index_select(1, padded_columns)
        padded_nan = torch.isnan(padded_values)
        padded_nan_rows = padded_nan.any(dim=1)
        if nan_policy == "sanitize":
            padded_scored = torch.where(
                padded_nan, -1.0e30, padded_values.float()
            )
            padded_best = padded_scored.max(dim=1).values
            padded_competition = padded_best >= best
        else:
            padded_scored = torch.where(
                padded_nan, -torch.inf, padded_values
            )
            padded_best = padded_scored.max(dim=1).values
            padded_competition = padded_nan_rows | (
                ~nan_rows & (padded_best >= best)
            )
    else:
        padded_competition = torch.zeros(
            rows, dtype=torch.bool, device=values.device
        )
    return (
        mismatch.sum(dtype=torch.int64),
        tie_rows.sum(dtype=torch.int64),
        nan_rows.sum(dtype=torch.int64),
        neg_inf_rows.sum(dtype=torch.int64),
        padded_rows.sum(dtype=torch.int64),
        padded_competition.sum(dtype=torch.int64),
        expected,
    )


class DraftLocalTop1Selector:
    """Use one exact score and token ID per TP rank, then merge candidates."""

    def __init__(
        self,
        head: Any,
        tp_group: Any,
        max_rows: int,
        device: torch.device,
        diagnostic: bool = False,
        logits_dtype: torch.dtype | None = None,
    ) -> None:
        self.tp_group = tp_group
        self.world_size = int(tp_group.world_size)
        self.max_rows = max(1, int(max_rows))
        self.device = torch.device(device)
        width = int(head.weight.shape[0])
        self.token_ids = local_vocab_token_ids(head, width, self.device)
        self.send_values = torch.full(
            (self.max_rows,), -torch.inf, dtype=torch.float32, device=self.device
        )
        self.send_ids = torch.full(
            (self.max_rows,), -1, dtype=torch.int64, device=self.device
        )
        self.recv_values = torch.empty(
            (self.world_size * self.max_rows,),
            dtype=torch.float32,
            device=self.device,
        )
        self.recv_ids = torch.empty(
            (self.world_size * self.max_rows,),
            dtype=torch.int64,
            device=self.device,
        )
        self.diagnostic_enabled = bool(diagnostic)
        self.diagnostic_token_ids = None
        self.diagnostic_token_order = None
        self.diagnostic_ordered_token_ids = None
        self.diagnostic_padded_columns = None
        self.diagnostic_recv_logits = None
        self.diagnostic_vocab_width = width
        self.diagnostic_counts = None
        if self.diagnostic_enabled:
            try:
                (
                    self.diagnostic_token_ids,
                    self.diagnostic_token_order,
                    self.diagnostic_ordered_token_ids,
                    self.diagnostic_padded_columns,
                ) = _all_rank_vocab_layout(
                    head, self.world_size, width, self.device
                )
                diagnostic_dtype = logits_dtype or getattr(
                    head.weight, "dtype", torch.float32
                )
                self.diagnostic_recv_logits = torch.empty(
                    (self.world_size * self.max_rows * width,),
                    dtype=diagnostic_dtype,
                    device=self.device,
                )
                self.diagnostic_counts = torch.zeros(
                    (24,), dtype=torch.int64, device=self.device
                )
                self.diagnostic_counts[8::12] = -1
                self.diagnostic_counts[9::12] = -1
                self.diagnostic_counts[10::12] = -1
                self.diagnostic_counts[11::12] = -1
            except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                self.diagnostic_enabled = False
                self.diagnostic_token_ids = None
                self.diagnostic_token_order = None
                self.diagnostic_ordered_token_ids = None
                self.diagnostic_padded_columns = None
                self.diagnostic_recv_logits = None
                self.diagnostic_counts = None
                _logger.warning(
                    "WARN draft local top1 diagnostic setup is unsupported; "
                    "continuing without comparison: %s",
                    exc,
                )

    def _grow(self, rows: int) -> None:
        if rows <= self.max_rows:
            return
        self.max_rows = rows
        self.send_values = torch.full(
            (rows,), -torch.inf, dtype=torch.float32, device=self.device
        )
        self.send_ids = torch.full((rows,), -1, dtype=torch.int64, device=self.device)
        self.recv_values = torch.empty(
            (self.world_size * rows,), dtype=torch.float32, device=self.device
        )
        self.recv_ids = torch.empty(
            (self.world_size * rows,), dtype=torch.int64, device=self.device
        )
        if self.diagnostic_enabled and self.diagnostic_recv_logits is not None:
            self.diagnostic_recv_logits = torch.empty(
                (self.world_size * rows * self.diagnostic_vocab_width,),
                dtype=self.diagnostic_recv_logits.dtype,
                device=self.device,
            )
        _logger.warning("WARN draft local top1 buffers grew to %d rows", rows)

    def _select_ids(self, logits: torch.Tensor, *, nan_policy: str) -> torch.Tensor:
        rows = int(logits.shape[0])
        self._grow(rows)
        local_values, local_ids = _local_candidates(
            logits, self.token_ids, nan_policy=nan_policy
        )
        self.send_values.fill_(-torch.inf)
        self.send_ids.fill_(-1)
        self.send_values[:rows].copy_(local_values)
        self.send_ids[:rows].copy_(local_ids)
        self.tp_group.all_gather_into_tensor(self.recv_values, self.send_values)
        self.tp_group.all_gather_into_tensor(self.recv_ids, self.send_ids)
        values = self.recv_values.view(self.world_size, self.max_rows)[:, :rows]
        ids = self.recv_ids.view(self.world_size, self.max_rows)[:, :rows]
        return _merge_local_candidates(values, ids, nan_policy=nan_policy)

    @torch.no_grad()
    def select(
        self, logits: torch.Tensor, *, compare: bool = False
    ) -> torch.Tensor:
        """Select draft-forward IDs and optionally compare with full logits."""
        selected = self._select_ids(logits, nan_policy="sanitize")
        if compare and self.diagnostic_enabled:
            self._record_comparison(logits, selected, "forward", "sanitize")
        return selected.unsqueeze(1)

    @torch.no_grad()
    def observe_extend(self, logits: torch.Tensor) -> None:
        """Compare a diagnostic local selection with draft-extend argmax."""
        if not self.diagnostic_enabled:
            return
        try:
            selected = self._select_ids(logits, nan_policy="raw")
            self._record_comparison(logits, selected, "extend", "raw")
        except Exception as exc:
            self.diagnostic_enabled = False
            _logger.warning(
                "WARN draft local top1 extend diagnostic failed; continuing "
                "without comparison: %s",
                exc,
            )

    @torch.no_grad()
    def observe_forward(self, logits: torch.Tensor) -> None:
        """Compare a diagnostic local selection with draft-forward argmax."""
        if not self.diagnostic_enabled:
            return
        try:
            selected = self._select_ids(logits, nan_policy="sanitize")
            self._record_comparison(logits, selected, "forward", "sanitize")
        except Exception as exc:
            self.diagnostic_enabled = False
            _logger.warning(
                "WARN draft local top1 forward diagnostic failed; continuing "
                "without comparison: %s",
                exc,
            )

    def _record_comparison(
        self,
        logits: torch.Tensor,
        selected: torch.Tensor,
        path: str,
        nan_policy: str,
    ) -> None:
        if (
            not self.diagnostic_enabled
            or self.diagnostic_token_ids is None
            or self.diagnostic_token_order is None
            or self.diagnostic_ordered_token_ids is None
            or self.diagnostic_padded_columns is None
            or self.diagnostic_recv_logits is None
        ):
            return
        try:
            rows, width = logits.shape
            if rows == 0:
                return
            gathered_len = self.world_size * rows * width
            if self.diagnostic_recv_logits.dtype != logits.dtype:
                self.diagnostic_recv_logits = torch.empty(
                    (self.world_size * self.max_rows * width,),
                    dtype=logits.dtype,
                    device=logits.device,
                )
            gathered_flat = self.diagnostic_recv_logits[:gathered_len]
            self.tp_group.all_gather_into_tensor(
                gathered_flat, logits.contiguous().view(-1)
            )
            gathered = gathered_flat.view(self.world_size, rows, width)
            metrics = _diagnostic_metrics(
                gathered,
                self.diagnostic_token_ids,
                self.diagnostic_token_order,
                self.diagnostic_ordered_token_ids,
                self.diagnostic_padded_columns,
                selected,
                nan_policy=nan_policy,
            )
            mismatch, ties, nans, neg_inf, padded, padded_competition, expected = metrics
            mismatch_rows = selected.reshape(-1).to(torch.int64) != expected
            mismatch_any = mismatch_rows.any()
            first_row = torch.argmax(mismatch_rows.to(torch.int64))
            first_index = first_row.reshape(1)
            first_selected = selected.reshape(-1).gather(0, first_index).squeeze(0).to(torch.int64)
            first_expected = expected.gather(0, first_index).squeeze(0)

            offset = 0 if path == "forward" else 12
            state = self.diagnostic_counts
            if state is None:
                return
            previous_calls = state[offset + 7].clone()
            counts = (
                torch.ones((), dtype=torch.int64, device=logits.device) * rows,
                mismatch,
                ties,
                nans,
                neg_inf,
                padded,
                padded_competition,
                torch.ones((), dtype=torch.int64, device=logits.device),
            )
            for index, value in enumerate(counts):
                state[offset + index].add_(value)
            record_first = (state[offset + 8] < 0) & mismatch_any
            first_fields = (
                previous_calls + 1,
                first_row,
                first_selected,
                first_expected,
            )
            for index, value in enumerate(first_fields, start=8):
                state[offset + index].copy_(
                    torch.where(record_first, value.to(torch.int64), state[offset + index])
                )
        except Exception as exc:
            self.diagnostic_enabled = False
            _logger.warning(
                "WARN draft local top1 diagnostic failed; continuing without "
                "comparison: %s",
                exc,
            )

    @torch.no_grad()
    def drain_diagnostic_counts(self) -> dict[str, int] | None:
        """Read and reset accumulated GPU metrics outside graph execution."""
        if self.diagnostic_counts is None:
            return None
        try:
            raw = self.diagnostic_counts.detach().cpu().tolist()
            self.diagnostic_counts.zero_()
            self.diagnostic_counts[8::12] = -1
            self.diagnostic_counts[9::12] = -1
            self.diagnostic_counts[10::12] = -1
            self.diagnostic_counts[11::12] = -1
        except Exception as exc:
            self.diagnostic_enabled = False
            _logger.warning(
                "WARN draft local top1 diagnostic counters are unavailable; "
                "continuing without comparison: %s",
                exc,
            )
            return None

        result: dict[str, int] = {}
        for offset, path in ((0, "forward"), (12, "extend")):
            result[f"{path}_rows"] = int(raw[offset])
            result[f"{path}_mismatches"] = int(raw[offset + 1])
            result[f"{path}_tie_rows"] = int(raw[offset + 2])
            result[f"{path}_nan_rows"] = int(raw[offset + 3])
            result[f"{path}_negative_inf_rows"] = int(raw[offset + 4])
            result[f"{path}_padded_rows"] = int(raw[offset + 5])
            result[f"{path}_padded_competition_rows"] = int(raw[offset + 6])
            result[f"{path}_calls"] = int(raw[offset + 7])
            if raw[offset + 8] >= 0:
                result[f"first_{path}_mismatch"] = {
                    "call": int(raw[offset + 8]),
                    "row": int(raw[offset + 9]),
                    "selected_id": int(raw[offset + 10]),
                    "expected_id": int(raw[offset + 11]),
                }
        return result

    @torch.no_grad()
    def reset_diagnostic_counts(self) -> None:
        """Drop capture and warmup activity before the server handles requests."""
        if self.diagnostic_counts is None:
            return
        self.diagnostic_counts.zero_()
        self.diagnostic_counts[8::12] = -1
        self.diagnostic_counts[9::12] = -1
        self.diagnostic_counts[10::12] = -1
        self.diagnostic_counts[11::12] = -1


def _all_rank_vocab_layout(
    head: Any, world_size: int, width: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build shard mappings and logical-vocabulary order before graph capture."""
    required = (
        "num_embeddings_padded",
        "org_vocab_size_padded",
        "num_embeddings",
        "org_vocab_size",
    )
    if any(not hasattr(head, name) for name in required):
        raise ValueError("lm_head lacks full vocabulary shard metadata")
    get_indices = getattr(head, "_get_indices", None)
    if not callable(get_indices):
        raise ValueError("lm_head cannot describe all vocabulary shards")

    total_padded = int(head.num_embeddings_padded)
    org_padded = int(head.org_vocab_size_padded)
    total_vocab = int(head.num_embeddings)
    org_vocab = int(head.org_vocab_size)
    rows: list[list[int]] = []
    for rank in range(world_size):
        shard = get_indices(
            total_padded,
            org_padded,
            total_vocab,
            org_vocab,
            rank,
            world_size,
        )
        rows.append(_local_vocab_token_ids_py(shard, width))

    flat_ids = [token_id for row in rows for token_id in row]
    valid_columns = [
        (token_id, column)
        for column, token_id in enumerate(flat_ids)
        if token_id >= 0
    ]
    valid_columns.sort(key=lambda item: item[0])
    ordered_ids = [token_id for token_id, _ in valid_columns]
    if len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("vocabulary shards contain duplicate global token IDs")
    if ordered_ids != list(range(total_vocab)):
        raise ValueError("vocabulary shards do not cover the logical vocabulary")
    token_order = [column for _, column in valid_columns]
    padded_columns = [
        column for column, token_id in enumerate(flat_ids) if token_id < 0
    ]
    return (
        torch.tensor(rows, dtype=torch.int64, device=device),
        torch.tensor(token_order, dtype=torch.int64, device=device),
        torch.tensor(ordered_ids, dtype=torch.int64, device=device),
        torch.tensor(padded_columns, dtype=torch.int64, device=device),
    )
