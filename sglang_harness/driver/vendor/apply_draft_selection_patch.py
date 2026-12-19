#!/usr/bin/env python3
"""Install exact draft top-1 and accepted-row selection on SGLang."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import shutil

MARKER = "SGLANG_DRAFT_SELECTION_PATCH"


def replace_once(source: str, anchor: str, replacement: str, label: str) -> str:
    count = source.count(anchor)
    if count != 1:
        raise ValueError(f"{label}: expected one patch anchor, found {count}")
    return source.replace(anchor, replacement, 1)


def patch_mtp(source: str) -> str:
    if f"{MARKER}:mtp" in source:
        return source
    anchor = "        self.logits_processor = LogitsProcessor(config)\n"
    result = replace_once(
        source, anchor, anchor + f"        # {MARKER}:mtp\n"
        "        self.logits_processor._draft_local_top1_selector = None\n"
        "        self.logits_processor._draft_local_top1_diagnostic = None\n",
        "Qwen4 MTP",
    )
    ast.parse(result)
    return result


def patch_logits(source: str) -> str:
    if f"{MARKER}:logits" in source:
        return source
    anchor = "        if self.logit_scale is not None:\n            logits.mul_(self.logit_scale)\n\n"
    insert = f'''        # {MARKER}:logits
        selector = getattr(self, "_draft_local_top1_selector", None)
        diagnostic = getattr(self, "_draft_local_top1_diagnostic", None)
        if selector is not None and logits_metadata.forward_mode.is_decode_or_idle():
            if self.final_logit_softcapping:
                if not (_is_npu or _is_cpu):
                    fused_softcap(logits, self.final_logit_softcapping)
                else:
                    logits = self.final_logit_softcapping * torch.tanh(
                        logits / self.final_logit_softcapping
                    )
            return selector.select(logits, compare=diagnostic is not None)

        if diagnostic is not None and (
            logits_metadata.forward_mode.is_decode_or_idle()
            or logits_metadata.forward_mode.is_draft_extend_v2()
        ):
            diagnostic_logits = logits
            if self.final_logit_softcapping:
                diagnostic_logits = logits.clone()
                if not (_is_npu or _is_cpu):
                    fused_softcap(diagnostic_logits, self.final_logit_softcapping)
                else:
                    diagnostic_logits = self.final_logit_softcapping * torch.tanh(
                        diagnostic_logits / self.final_logit_softcapping
                    )
            if logits_metadata.forward_mode.is_decode_or_idle():
                diagnostic.observe_forward(diagnostic_logits)
            else:
                diagnostic.observe_extend(diagnostic_logits)

'''
    result = replace_once(source, anchor, anchor + insert, "logits processor")
    ast.parse(result)
    return result


def patch_worker(source: str) -> str:
    if f"{MARKER}:worker" in source:
        return source
    end = "    def init_attention_backend(self):\n"
    setup = '''        # SGLANG_DRAFT_SELECTION_PATCH:worker
        # Exact distributed selection is limited to plain TP4.
        from sglang.srt.speculative.draft_selection import (
            DraftLocalTop1Selector, feature_start, requested_features,
        )
        from sglang.srt.speculative.draft_selection import (
            DRAFT_LOCAL_TOP1_DIAGNOSTIC_ENV,
        )
        from sglang.srt.speculative.draft_selection import (
            report_draft_local_top1_diagnostic,
        )
        from sglang.srt.distributed import get_tp_group
        import os as _selection_os

        parallel = get_parallel()
        plain_tp4 = (
            parallel.tp_size == 4
            and not parallel.config.enable_dp_attention
            and not parallel.config.enable_dp_lm_head
            and not parallel.config.enable_tp_lm_head_all_to_all
        )
        processor = getattr(self.draft_runner.model, "logits_processor", None)
        local_requested, rows_requested = requested_features(_selection_os.environ)
        diagnostic_requested = (
            _selection_os.environ.get(DRAFT_LOCAL_TOP1_DIAGNOSTIC_ENV) == "1"
        )
        selector_supported = (
            plain_tp4 and _is_cuda and self.topk == 1
            and not get_spec().speculative_use_rejection_sampling
            and self.hot_token_id is None
            and getattr(self.draft_runner.model, "hot_token_id", None) is None
            and processor is not None and hasattr(self.draft_runner.model, "lm_head")
        )
        local_enabled = bool(local_requested and selector_supported)
        diagnostic_enabled = bool(diagnostic_requested and selector_supported)
        local_selector = None
        if local_enabled or diagnostic_enabled:
            try:
                max_rows = getattr(self.server_args, "max_running_requests", 128)
                local_selector = DraftLocalTop1Selector(
                    self.draft_runner.model.lm_head, get_tp_group(), max_rows,
                    self.device, diagnostic=diagnostic_enabled,
                    logits_dtype=getattr(
                        self.draft_runner.model_config, "dtype", None
                    ),
                )
                diagnostic_enabled = (
                    diagnostic_enabled and local_selector.diagnostic_enabled
                )
            except (AttributeError, AssertionError, ValueError) as exc:
                local_enabled = False
                diagnostic_enabled = False
                local_selector = None
                if local_requested:
                    logger.warning(
                        "WARN draft local top1 setup is unsupported; using full draft logits: %s",
                        exc,
                    )
                if diagnostic_requested:
                    logger.warning(
                        "WARN draft local top1 diagnostic setup is unsupported; "
                        "continuing without comparison: %s",
                        exc,
                    )
        if diagnostic_requested and plain_tp4:
            try:
                status = torch.tensor(
                    [int(diagnostic_enabled)], dtype=torch.int32, device=self.device
                )
                statuses = torch.empty(
                    (parallel.tp_size,), dtype=torch.int32, device=self.device
                )
                get_tp_group().all_gather_into_tensor(statuses, status)
                diagnostic_enabled = bool(statuses.min().item())
            except Exception as exc:
                diagnostic_enabled = False
                logger.warning(
                    "WARN draft local top1 diagnostic setup consensus failed; "
                    "continuing without comparison: %s",
                    exc,
                )
        self.draft_local_top1_enabled = bool(local_enabled)
        feature_start(
            "draft_local_top1", self.draft_local_top1_enabled,
            requested=local_requested, tp_size=parallel.tp_size,
            plain_tp4=plain_tp4, topk=self.topk,
        )
        if local_requested:
            if local_enabled:
                processor._draft_local_top1_selector = local_selector
            else:
                logger.warning(
                    "WARN draft local top1 is unsupported; using full draft logits"
                )

        self.draft_local_top1_diagnostic_enabled = bool(diagnostic_enabled)
        self.draft_local_top1_diagnostic_selector = (
            local_selector if diagnostic_enabled else None
        )
        feature_start(
            "draft_local_top1_diagnostic", self.draft_local_top1_diagnostic_enabled,
            requested=diagnostic_requested, tp_size=parallel.tp_size,
            plain_tp4=plain_tp4, setup_consensus=True,
            capture_warmup_excluded=True,
        )
        if diagnostic_enabled:
            processor._draft_local_top1_diagnostic = local_selector
        elif diagnostic_requested:
            logger.warning(
                "WARN draft local top1 diagnostic is unsupported; "
                "continuing without comparison"
            )

        self.draft_extend_select_before_head = bool(rows_requested and plain_tp4)
        feature_start(
            "draft_extend_select_before_head",
            self.draft_extend_select_before_head,
            requested=rows_requested, tp_size=parallel.tp_size,
            plain_tp4=plain_tp4,
        )
        if rows_requested:
            if not self.draft_extend_select_before_head:
                logger.warning(
                    "WARN draft-extend row selection is unsupported; using all rows"
                )

    def init_attention_backend(self):
'''
    result = replace_once(source, end, setup, "EAGLE worker setup")

    anchor = '''            if can_run_decode_cuda_graph:
                parent_list, top_scores_index, draft_tokens, draft_probs = (
                    self.cuda_graph_runner.execute(forward_batch)
                )
'''
    insert = '''            if can_run_decode_cuda_graph:
                parent_list, top_scores_index, draft_tokens, draft_probs = (
                    self.cuda_graph_runner.execute(forward_batch)
                )
                if self.draft_local_top1_enabled and n_inner:
                    from sglang.srt.speculative.draft_selection import feature_count
                    feature_count(
                        "draft_local_top1",
                        rows=len(batch.seq_lens) * n_inner,
                        calls=n_inner,
                    )
'''
    result = replace_once(result, anchor, insert, "draft graph counter")

    anchor = '''                if get_spec().speculative_use_rejection_sampling:
                    probs, topk_p, topk_index = sample_draft_proposal(
'''
    insert = '''                if self.draft_local_top1_enabled:
                    topk_index = logits_output.next_token_logits
                    topk_p = torch.ones_like(topk_index, dtype=torch.float32)
                    forward_batch.positions.add_(1)
                    from sglang.srt.speculative.draft_selection import feature_count
                    feature_count("draft_local_top1", rows=topk_index.shape[0])
                    if draft_tokens_topk1 is not None:
                        draft_tokens_topk1[:, i + 1].copy_(topk_index.reshape(-1))
                elif get_spec().speculative_use_rejection_sampling:
                    probs, topk_p, topk_index = sample_draft_proposal(
'''
    result = replace_once(result, anchor, insert, "draft decode")

    anchor = '''                maybe_detect_oob(
                    topk_index,
                    0,
                    logits_output.next_token_logits.shape[-1],
                    f"draft_forward step {i}: topk_index OOB vs vocab_size={logits_output.next_token_logits.shape[-1]}",
                )
'''
    insert = '''                if not self.draft_local_top1_enabled:
                    maybe_detect_oob(
                        topk_index, 0, logits_output.next_token_logits.shape[-1],
                        f"draft_forward step {i}: topk_index OOB vs vocab_size={logits_output.next_token_logits.shape[-1]}",
                    )
'''
    result = replace_once(result, anchor, insert, "draft token range check")

    anchor = "        return build_eagle_verify_input(\n"
    insert = '''        if self.draft_local_top1_diagnostic_enabled:
            from sglang.srt.speculative.draft_selection import (
                report_draft_local_top1_diagnostic,
            )
            report_draft_local_top1_diagnostic(
                self.draft_local_top1_diagnostic_selector,
                real_calls=(n_inner if not batch.forward_mode.is_idle() else 0),
                real_rows=(
                    len(batch.seq_lens) * n_inner
                    if not batch.forward_mode.is_idle() else 0
                ),
            )

'''
    result = replace_once(
        result, anchor, insert + anchor, "draft-forward diagnostic drain"
    )

    anchor = '''        select_index = (
            torch.arange(
                0,
                len(batch.seq_lens) * self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens,
                device=self.device,
            )
            + batch_result.accept_lens
            - 1
        )

'''
    result = replace_once(
        result, anchor,
        anchor + '''        if self.draft_extend_select_before_head:
            draft_extend_input.select_index = select_index

''',
        "draft-extend selected rows",
    )

    anchor = '''        maybe_detect_inf(
            draft_logits_output.next_token_logits,
            f"draft_extend_for_decode (cuda_graph={can_run_decode_cuda_graph})",
        )
'''
    result = replace_once(
        result, anchor,
        anchor + '''        if self.draft_local_top1_diagnostic_enabled:
            from sglang.srt.speculative.draft_selection import (
                report_draft_local_top1_diagnostic,
            )
            report_draft_local_top1_diagnostic(
                self.draft_local_top1_diagnostic_selector,
                real_calls=(0 if batch.forward_mode.is_idle() else 1),
                real_rows=(0 if batch.forward_mode.is_idle() else len(batch.seq_lens)),
            )
''',
        "draft-extend diagnostic drain",
    )

    anchor = "    def draft(self, batch: ScheduleBatch):\n"
    insert = '''        if self.draft_local_top1_diagnostic_enabled:
            self.draft_local_top1_diagnostic_selector.reset_diagnostic_counts()

'''
    result = replace_once(
        result, anchor, insert + anchor, "reset capture diagnostic counts"
    )

    anchor = '''        draft_logits_output.next_token_logits = draft_logits_output.next_token_logits[
            select_index
        ]
        if draft_logits_output.hidden_states is not None:
            draft_logits_output.hidden_states = draft_logits_output.hidden_states[
                select_index
            ]
'''
    insert = '''        if self.draft_extend_select_before_head:
            draft_logits_output.next_token_logits = draft_logits_output.next_token_logits[
                : len(select_index)
            ]
            from sglang.srt.speculative.draft_selection import feature_count
            feature_count("draft_extend_select_before_head", rows=len(select_index))
        else:
            draft_logits_output.next_token_logits = draft_logits_output.next_token_logits[
                select_index
            ]
        if draft_logits_output.hidden_states is not None:
            draft_logits_output.hidden_states = draft_logits_output.hidden_states[
                select_index
            ]
'''
    result = replace_once(result, anchor, insert, "draft-extend output rows")
    ast.parse(result)
    return result


def patch_graph(source: str) -> str:
    if f"{MARKER}:graph" in source:
        return source
    anchor = "    dsa_seed_topk_capture: Optional[torch.Tensor] = None\n\n\nclass EAGLEDraftExtendCudaGraphRunner"
    result = replace_once(
        source, anchor,
        "    dsa_seed_topk_capture: Optional[torch.Tensor] = None\n"
        "    select_index: Optional[torch.Tensor] = None\n\n\n"
        "class EAGLEDraftExtendCudaGraphRunner",
        "graph selection buffer field",
    )
    anchor = '        self.captured_req_width = resolve_num_tokens_per_req(phase="draft_extend")\n'
    result = replace_once(
        result, anchor,
        anchor + f'''        # {MARKER}:graph
        self.draft_extend_select_before_head = bool(
            getattr(eagle_worker, "draft_extend_select_before_head", False)
        )
''',
        "graph selection mode",
    )
    anchor = '''            next_token_logits_buffer = (
                self.model_runner.graph_shared_output.get_logits_buffer(
                    vocab_size, rows=self.max_bs * self.captured_req_width
                )
            )
'''
    result = replace_once(
        result, anchor,
        '''            logits_rows = (
                self.max_bs if self.draft_extend_select_before_head
                else self.max_bs * self.captured_req_width
            )
            next_token_logits_buffer = (
                self.model_runner.graph_shared_output.get_logits_buffer(
                    vocab_size, rows=logits_rows
                )
            )
            select_index = (
                torch.arange(self.max_bs, dtype=torch.int64)
                * self.captured_req_width + self.captured_req_width - 1
            )
''',
        "graph output buffers",
    )
    anchor = "            dsa_seed_topk_capture=dsa_seed_topk_capture,\n        )\n"
    result = replace_once(
        result, anchor,
        "            dsa_seed_topk_capture=dsa_seed_topk_capture,\n"
        "            select_index=select_index,\n        )\n",
        "graph selection buffer init",
    )
    anchor = '''        if (
            spec_info is not None
            and spec_info.num_tokens_per_req > 0
'''
    result = replace_once(
        result, anchor,
        '''        if (
            self.draft_extend_select_before_head
            and getattr(spec_info, "select_index", None) is None
        ):
            return False

''' + anchor,
        "graph fallback guard",
    )
    anchor = "        next_token_logits_buffer = buffers.next_token_logits_buffer[:num_tokens]\n"
    result = replace_once(
        result, anchor,
        "        next_token_logits_buffer = buffers.next_token_logits_buffer[\n"
        "            : bs if self.draft_extend_select_before_head else num_tokens\n"
        "        ]\n",
        "captured logits rows",
    )
    anchor = '''            # Padded tree width per req; drives the constant qo layout.
            num_tokens_per_req=self.captured_req_width,
        )
'''
    result = replace_once(
        result, anchor,
        '''            # Padded tree width per req; drives the constant qo layout.
            num_tokens_per_req=self.captured_req_width,
            select_index=(
                buffers.select_index[:bs]
                if self.draft_extend_select_before_head else None
            ),
        )
''',
        "captured select index",
    )
    anchor = "            capture_hidden_mode=CaptureHiddenMode.LAST,\n"
    result = replace_once(
        result, anchor,
        '''            capture_hidden_mode=(
                CaptureHiddenMode.FULL
                if self.draft_extend_select_before_head
                else CaptureHiddenMode.LAST
            ),
''',
        "full hidden capture for selected logits",
    )
    anchor = '''        if bs * self.captured_req_width != num_tokens:
            buffers.seq_lens.fill_(self.seq_len_fill_value)
'''
    result = replace_once(
        result, anchor,
        '''        if self.draft_extend_select_before_head:
            buffers.select_index[:bs].copy_(self.select_index_default[:bs])
            actual_index = getattr(forward_batch.spec_info, "select_index", None)
            if actual_index is not None:
                buffers.select_index[:raw_bs].copy_(actual_index)
                forward_batch.spec_info.select_index = buffers.select_index[:bs]

''' + anchor,
        "replay select-index copy",
    )
    anchor = '''        self.buffers.share_buffers()

        self.backend = resolve_decode_backend(self)
'''
    result = replace_once(
        result, anchor,
        '''        self.buffers.share_buffers()
        self.select_index_default = select_index.clone()

        self.backend = resolve_decode_backend(self)
''',
        "graph select-index defaults",
    )
    anchor = '''        out = LogitsProcessorOutput(
            next_token_logits=out.next_token_logits[:num_tokens],
            hidden_states=out.hidden_states[:num_tokens],
        )
'''
    result = replace_once(
        result, anchor,
        '''        output_rows = bs if self.draft_extend_select_before_head else num_tokens
        out = LogitsProcessorOutput(
            next_token_logits=out.next_token_logits[:output_rows],
            hidden_states=out.hidden_states[:num_tokens],
        )
''',
        "graph selected output",
    )
    ast.parse(result)
    return result


PATCHERS = {
    "models/qwen4_exp_mtp.py": patch_mtp,
    "layers/logits_processor.py": patch_logits,
    "speculative/eagle_worker_v2.py": patch_worker,
    "speculative/eagle_draft_extend_cuda_graph_runner.py": patch_graph,
}


def patch_files(runtime_srt: Path, helper_source: Path) -> list[tuple[Path, bool]]:
    helper_target = runtime_srt / "speculative/draft_selection.py"
    helper_target.parent.mkdir(parents=True, exist_ok=True)
    helper_changed = (
        not helper_target.exists()
        or helper_target.read_bytes() != helper_source.read_bytes()
    )
    if helper_changed and helper_target.resolve() != helper_source.resolve():
        shutil.copyfile(helper_source, helper_target)
    results = [(helper_target, helper_changed)]
    for relative, patcher in PATCHERS.items():
        path = runtime_srt / relative
        old = path.read_text()
        new = patcher(old)
        changed = new != old
        if changed:
            path.write_text(new)
        results.append((path, changed))
    return results


def resolve_runtime_srt(runtime_path: Path) -> Path:
    """Accept either the site-packages directory or its parent runtime root."""
    direct = runtime_path / "sglang/srt"
    nested = runtime_path / "site-packages/sglang/srt"
    if direct.is_dir():
        return direct
    if nested.is_dir():
        return nested
    raise FileNotFoundError(
        f"no SGLang source found under {runtime_path} or {runtime_path / 'site-packages'}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument(
        "--helper-source",
        type=Path,
        default=Path(__file__).resolve().parent / "draft_selection.py",
    )
    args = parser.parse_args()
    runtime_srt = resolve_runtime_srt(args.runtime_root)
    for path, changed in patch_files(runtime_srt, args.helper_source):
        print(f"SGLANG_DRAFT_SELECTION path={path} changed={str(changed).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
