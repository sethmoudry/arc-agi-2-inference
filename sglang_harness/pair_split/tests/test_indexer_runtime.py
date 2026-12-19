"""CPU integration tests for the guarded QSA DCP production selector."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
QSA_DIR = ROOT / "patch/files/sglang/srt/layers/attention/qsa"
INDEXER_SOURCE = QSA_DIR / "qsa_indexer.py"
BACKEND_SOURCE = ROOT / "patch/files/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
METADATA_SOURCE = QSA_DIR / "metadata.py"
KERNEL_SOURCE = ROOT / "tests/fixtures/base/sglang/srt/layers/attention/qsa/kernel.py"
SCORER_SOURCE = QSA_DIR / "dcp_indexer_kernels.py"


def _extract_functions(path: Path, names: set[str], namespace: dict):
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    missing = names - {node.name for node in nodes}
    if missing:
        raise AssertionError(f"Missing source functions in {path}: {sorted(missing)}")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


def _extract_indexer_methods():
    tree = ast.parse(INDEXER_SOURCE.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "QSAIndexer")
    names = {"select_dcp_tokens", "forward_cuda"}
    nodes = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise AssertionError("QSAIndexer DCP production methods are missing")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.Module(body=[future, *nodes], type_ignores=[])
    namespace = {"torch": torch}
    exec(compile(ast.fix_missing_locations(module), str(INDEXER_SOURCE), "exec"), namespace)
    return namespace


def _extract_method(path: Path, class_name: str, method_name: str, namespace: dict):
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])), str(path), "exec"), namespace)
    return namespace[method_name]


def _load_runtime_helpers():
    from test_indexer_candidates import indexer as packed_candidates

    # Load the production CPU scorer body without importing Triton. The CPU
    # branch is ordinary Torch and remains the exact shipped implementation.
    scorer_namespace = {"torch": torch}
    _extract_functions(SCORER_SOURCE, {"packed_indexer_scores"}, scorer_namespace)

    # Load the shipped paged metadata builder and token expander. The latter
    # dispatches to its Torch reference because these tests use CPU tensors.
    metadata_namespace = {"torch": torch}
    _extract_functions(METADATA_SOURCE, {"compressed_decode_view"}, metadata_namespace)
    # get_dcp_indexer_inputs is a class method, so extract it from the struct.
    metadata_tree = ast.parse(METADATA_SOURCE.read_text())
    metadata_class = next(node for node in metadata_tree.body if isinstance(node, ast.ClassDef) and node.name == "QSAIndexerMetadata")
    method_node = next(node for node in metadata_class.body if isinstance(node, ast.FunctionDef) and node.name == "get_dcp_indexer_inputs")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, method_node], type_ignores=[])), str(METADATA_SOURCE), "exec"), metadata_namespace)

    kernel_namespace = {"torch": torch}
    _extract_functions(KERNEL_SOURCE, {"torch_expand_qsa_block_indices", "triton_expand_qsa_block_indices", "expand_qsa_block_indices"}, kernel_namespace)
    indexer_namespace = _extract_indexer_methods()
    indexer_namespace["expand_qsa_block_indices"] = kernel_namespace["expand_qsa_block_indices"]
    return packed_candidates, scorer_namespace, metadata_namespace, kernel_namespace, indexer_namespace


PACKED, SCORER, META, KERNEL, INDEXER = _load_runtime_helpers()


def _module_tree(modules: dict[str, types.ModuleType]):
    """Make the short namespace parents required by runtime imports."""
    expanded = dict(modules)
    for name in list(modules):
        parts = name.split(".")
        for end in range(1, len(parts)):
            parent = ".".join(parts[:end])
            expanded.setdefault(parent, types.ModuleType(parent))
    return expanded


class _PairGroup:
    world_size = 2

    def __init__(self, *, local_rank, q, peer_cache, pages, row_to_batch, positions, lengths, scorer):
        self.local_rank = local_rank
        self.q = q
        self.peer_cache = peer_cache
        self.pages = pages
        self.row_to_batch = row_to_batch
        self.positions = positions
        self.lengths = lengths
        self.scorer = scorer
        self.calls = 0

    def all_gather(self, local, dim):
        self.calls += 1
        peer_rank = 1 - self.local_rank
        peer = self.scorer(
            self.q,
            self.peer_cache[peer_rank],
            self.pages,
            self.row_to_batch,
            self.positions,
            self.lengths,
            peer_rank,
            heads=4,
            topk=512,
        )
        peer = torch.topk(peer, 512, dim=1, largest=True, sorted=True).values
        # Distributed all_gather returns outputs in global rank order, not
        # local-then-peer order. This matters when rank 1 invokes the selector.
        return torch.cat((local, peer), dim=dim) if self.local_rank == 0 else torch.cat((peer, local), dim=dim)


class _QSAForwardMode:
    is_decode = lambda self: True
    is_target_verify = lambda self: False
    is_draft_extend_v2 = lambda self: False


def _paged_slots(page_ids: list[int], page_tokens: int = 64) -> torch.Tensor:
    slots = torch.zeros(page_tokens * len(page_ids), dtype=torch.int32)
    for col, page_id in enumerate(page_ids):
        start = col * page_tokens
        slots[start : start + page_tokens] = page_id * page_tokens + torch.arange(page_tokens)
    return slots


def _make_cache(rank: int, page_columns: dict[int, int]) -> torch.Tensor:
    cache = torch.zeros((max(page_columns, default=0) * 8 + 8, 1, 128), dtype=torch.float32)
    for page_id, page_column in page_columns.items():
        for local in range(8):
            global_group = page_column * 16 + local * 2 + rank
            score = float((global_group * 13) % 17)
            # With four all-one Q heads, the MQA score is exactly the selected
            # integer up to one shared scalar rounding. Equal scores use the
            # same key value and therefore remain exact ties.
            key_value = score / (4.0 * (128.0**0.5))
            cache[page_id * 8 + local, 0].fill_(key_value)
    return cache


def _make_metadata(*, graph: bool, caches: dict[int, torch.Tensor]):
    lengths = torch.tensor([128, 64, 1], dtype=torch.int32)
    query_positions = torch.tensor([127, 59, 0], dtype=torch.int32)
    row_to_batch = torch.arange(3, dtype=torch.int32)
    pages = torch.tensor([[7, 2], [3, 0], [0, 0]], dtype=torch.int32)
    token_slots = torch.zeros((3, 128), dtype=torch.int32)
    token_slots[0] = _paged_slots([7, 2])
    token_slots[1, :64] = _paged_slots([3])

    pool = types.SimpleNamespace(
        qsa_dcp_size=2,
        qsa_dcp_rank=0,
        qsa_compressed_page_size=8,
        qsa_compressed_logical_page_size=16,
        get_qsa_compressed_k_buffer=lambda layer_id: caches[0],
    )
    metadata = types.SimpleNamespace(
        token_to_kv_pool=pool,
        is_cuda_graph=graph,
        graph_compressed_page_table=pages if graph else None,
        decode_page_table=None,
        sequence_lengths=lengths,
        token_slot_table=token_slots,
        token_to_batch_idx=row_to_batch,
        decode_logical_positions=query_positions,
        pending_ring_slots=torch.zeros(3, dtype=torch.int64),
        compress_member_rows=None,
        has_cross_prefix_group=False,
        prefill_all_visible=False,
        compress_ratio=4,
    )
    metadata.get_token_to_batch_idx = lambda: metadata.token_to_batch_idx
    metadata.get_seqlens_expanded = lambda: metadata.sequence_lengths.index_select(
        0, metadata.token_to_batch_idx.long()
    )
    metadata.get_seqlens_int32 = lambda: metadata.sequence_lengths.to(torch.int32)
    metadata.get_dcp_indexer_inputs = types.MethodType(META["get_dcp_indexer_inputs"], metadata)
    return metadata, pages, row_to_batch, query_positions, lengths


def _dense_expected(q, caches, pages, positions, lengths, topk=512):
    blocks = []
    for row in range(q.shape[0]):
        visible = min(int(positions[row]) + 1, int(lengths[row])) // 4
        scores = []
        for group in range(visible):
            page_column, in_page = divmod(group, 16)
            page_id = int(pages[row, page_column])
            owner = group % 2
            local_group = in_page // 2
            key = caches[owner][page_id * 8 + local_group, 0]
            score = torch.relu((q[row].float() * key).sum(-1)).sum().item() * (128.0**-0.5)
            scores.append((score, group))
        scores.sort(key=lambda item: (-item[0], item[1]))
        selected = [group for _, group in scores[:topk]]
        blocks.append(selected + [-1] * (topk - len(selected)))
    return torch.tensor(blocks, dtype=torch.int32)


class IndexerRuntimeIntegrationTests(unittest.TestCase):
    def run_guarded_selector(self, *, graph: bool, rank: int):
        page_columns = {7: 0, 2: 1, 3: 0}
        caches = {r: _make_cache(r, page_columns) for r in (0, 1)}
        metadata, pages, row_to_batch, query_positions, lengths = _make_metadata(
            graph=graph, caches=caches
        )
        metadata.token_to_kv_pool.qsa_dcp_rank = rank
        metadata.token_to_kv_pool.get_qsa_compressed_k_buffer = (
            lambda layer_id: caches[rank]
        )
        q = torch.ones((3, 4, 128), dtype=torch.float32)
        group = _PairGroup(
            local_rank=rank, q=q, peer_cache=caches, pages=pages,
            row_to_batch=row_to_batch, positions=query_positions, lengths=lengths,
            scorer=SCORER["packed_indexer_scores"],
        )
        parallel_module = types.ModuleType("sglang.srt.runtime_context")
        parallel_module.get_parallel = lambda: types.SimpleNamespace(dcp_group=group)
        dcp_module = types.ModuleType("sglang.srt.layers.attention.qsa.dcp_indexer")
        for name in ("pack_candidates", "merge_candidates", "local_candidates", "gather_candidates"):
            setattr(dcp_module, name, getattr(PACKED, name))
        kernel_module = types.ModuleType("sglang.srt.layers.attention.qsa.dcp_indexer_kernels")
        kernel_module.packed_indexer_scores = SCORER["packed_indexer_scores"]
        fake_modules = _module_tree({
            "sglang.srt.runtime_context": parallel_module,
            "sglang.srt.layers.attention.qsa.dcp_indexer": dcp_module,
            "sglang.srt.layers.attention.qsa.dcp_indexer_kernels": kernel_module,
        })

        selector = types.SimpleNamespace(
            layer_id=0, token_topk=2048, compress_ratio=4,
            block_topk=512, index_n_heads=4, query=q,
        )
        selector.select_dcp_tokens = types.MethodType(INDEXER["select_dcp_tokens"], selector)
        selector.forward_cuda = types.MethodType(INDEXER["forward_cuda"], selector)

        def project_qk(self, hidden, positions, **kwargs):
            return self.query, torch.zeros((hidden.shape[0], 1, 128)), True

        def update_key_state_and_compress(self, *args, **kwargs):
            return None

        selector.project_qk = types.MethodType(project_qk, selector)
        selector.update_key_state_and_compress = types.MethodType(update_key_state_and_compress, selector)
        batch = types.SimpleNamespace(forward_mode=_QSAForwardMode(), positions=query_positions)
        hidden = torch.zeros((3, 512), dtype=torch.float32)
        with patch.dict(sys.modules, fake_modules):
            result = selector.forward_cuda(hidden, query_positions, batch, metadata)
        return result, group, q, caches, pages, query_positions, lengths

    def test_guarded_decode_selector_matches_dense_for_eager_and_graph_pages(self):
        expected_by_mode = []
        for graph in (False, True):
            rank_outputs = []
            for rank in (0, 1):
                output, group, q, caches, pages, positions, lengths = self.run_guarded_selector(
                    graph=graph, rank=rank
                )
                self.assertEqual(group.calls, 1)
                blocks = _dense_expected(q, caches, pages, positions, lengths)
                expected = KERNEL["expand_qsa_block_indices"](
                    blocks, positions, lengths, compress_ratio=4, token_topk=2048
                )
                self.assertTrue(torch.equal(output, expected))
                self.assertEqual(tuple(output.shape), (3, 2051))
                self.assertEqual(output[2, :4].tolist(), [0, -1, -1, -1])
                # The first request pages are deliberately permuted. Selected
                # group IDs remain logical order keys, not physical page IDs.
                rank_outputs.append(output)
            self.assertTrue(torch.equal(rank_outputs[0], rank_outputs[1]))
            expected_by_mode.append(rank_outputs[0])
        self.assertTrue(torch.equal(expected_by_mode[0], expected_by_mode[1]))

    def test_zero_row_selector_returns_fixed_width_without_collective(self):
        cache = torch.zeros((8, 1, 128), dtype=torch.float32)
        pool = types.SimpleNamespace(
            qsa_dcp_size=2, qsa_dcp_rank=0,
            qsa_compressed_page_size=8, qsa_compressed_logical_page_size=16,
            get_qsa_compressed_k_buffer=lambda layer_id: cache,
        )
        metadata = types.SimpleNamespace(
            token_to_kv_pool=pool, is_cuda_graph=False, decode_page_table=None,
            sequence_lengths=torch.zeros(0, dtype=torch.int32),
            token_slot_table=torch.zeros((0, 0), dtype=torch.int32),
            token_to_batch_idx=torch.zeros(0, dtype=torch.int32),
            decode_logical_positions=torch.zeros(0, dtype=torch.int32),
            pending_ring_slots=torch.zeros(0, dtype=torch.int64),
            compress_member_rows=None, has_cross_prefix_group=False,
            prefill_all_visible=False, compress_ratio=4,
        )
        metadata.get_token_to_batch_idx = lambda: metadata.token_to_batch_idx
        metadata.get_seqlens_expanded = lambda: metadata.sequence_lengths
        metadata.get_seqlens_int32 = lambda: metadata.sequence_lengths
        metadata.get_dcp_indexer_inputs = types.MethodType(META["get_dcp_indexer_inputs"], metadata)
        q = torch.empty((0, 4, 128))
        selector = types.SimpleNamespace(
            layer_id=0, token_topk=2048, compress_ratio=4,
            block_topk=512, index_n_heads=4,
        )
        selector.select_dcp_tokens = types.MethodType(INDEXER["select_dcp_tokens"], selector)
        parallel_module = types.ModuleType("sglang.srt.runtime_context")
        parallel_module.get_parallel = lambda: types.SimpleNamespace(dcp_group=types.SimpleNamespace(world_size=2))
        dcp_module = types.ModuleType("sglang.srt.layers.attention.qsa.dcp_indexer")
        dcp_module.gather_candidates = PACKED.gather_candidates
        kernel_module = types.ModuleType("sglang.srt.layers.attention.qsa.dcp_indexer_kernels")
        kernel_module.packed_indexer_scores = SCORER["packed_indexer_scores"]
        with patch.dict(sys.modules, _module_tree({
            "sglang.srt.runtime_context": parallel_module,
            "sglang.srt.layers.attention.qsa.dcp_indexer": dcp_module,
            "sglang.srt.layers.attention.qsa.dcp_indexer_kernels": kernel_module,
        })):
            output = selector.select_dcp_tokens(q, metadata, torch.zeros(0, dtype=torch.int32))
        self.assertEqual(tuple(output.shape), (0, 2051))

    def test_fused_compress_store_remaps_logical_slots_for_each_rank(self):
        method = _extract_method(INDEXER_SOURCE, "QSAIndexer", "_fused_compress_store", {"torch": torch})
        captured = {}

        def fused_stub(*args):
            captured["write_locs"] = args[6].clone()

        fused_module = types.ModuleType("sglang.kernels.ops.attention.qsa_indexer")
        fused_module.qsa_index_k_compress_store = fused_stub
        fake_modules = _module_tree({"sglang.kernels.ops.attention.qsa_indexer": fused_module})
        logical = torch.tensor([0, 16, 17, 18, 19], dtype=torch.int64)
        for rank, expected in (
            (0, [0, 8, 0, 9, 0]),
            (1, [0, 0, 8, 0, 9]),
        ):
            captured.clear()
            cache = torch.zeros((32, 1, 128), dtype=torch.float32)
            pool = types.SimpleNamespace(
                qsa_dcp_size=2,
                qsa_dcp_rank=rank,
                index_state_dtype=torch.float32,
                remap_qsa_compressed_write_locs=lambda locs, r=rank: torch.where(
                    (locs > 0) & (locs.remainder(2) == r), locs // 2,
                    torch.full_like(locs, -1),
                ),
                get_qsa_compressed_k_buffer=lambda layer_id: cache,
            )
            rotary = types.SimpleNamespace(cos_sin_cache=torch.empty(0), rotary_dim=64, is_neox_style=True)
            indexer = types.SimpleNamespace(
                layer_id=0,
                compress_ratio=4,
                rotary_emb=rotary,
                k_layernorm=types.SimpleNamespace(weight=types.SimpleNamespace(data=torch.empty(0)), variance_epsilon=1e-6),
                _rope_axis_map=lambda device: torch.empty(0, device=device),
            )
            source_keys = torch.zeros((5, 128), dtype=torch.float32)
            source_rope = torch.zeros((5, 3), dtype=torch.int64)
            with patch.dict(sys.modules, fake_modules):
                method(indexer, pool, logical, logical, source_keys=source_keys, source_rope=source_rope)
            self.assertEqual(captured["write_locs"].tolist(), expected)


if __name__ == "__main__":
    unittest.main()
