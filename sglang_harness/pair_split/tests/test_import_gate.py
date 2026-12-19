"""CPU import and source gate for pair_split Python payload files.

This checks syntax and source bindings for every payload file. It also runs the
actual QSA helper modules with CPU-safe stubs for their import-only dependencies.
It does not claim a canonical SGLang runtime import on this macOS host.
"""

from __future__ import annotations

import builtins
import py_compile
import symtable
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "patch/files"
SCRATCH = ROOT / "scratch/import_gate"


def payload_python_files() -> list[Path]:
    return sorted(
        path for path in PAYLOAD.rglob("*.py")
        if "__pycache__" not in path.parts
    )


def missing_global_names(source: str, filename: str) -> set[str]:
    """Find names used as globals but never bound by the module or builtins."""
    table = symtable.symtable(source, filename, "exec")
    module_names = {symbol.get_name() for symbol in table.get_symbols()}
    missing: set[str] = set()

    def visit(scope: symtable.SymbolTable) -> None:
        for symbol in scope.get_symbols():
            name = symbol.get_name()
            if (
                symbol.is_global()
                and name not in module_names
                and not hasattr(builtins, name)
            ):
                missing.add(name)
        for child in scope.get_children():
            visit(child)

    visit(table)
    return missing


def _package_stubs() -> dict[str, types.ModuleType]:
    modules: dict[str, types.ModuleType] = {}

    def module(name: str, *, package: bool = False, **attrs) -> types.ModuleType:
        item = types.ModuleType(name)
        if package:
            item.__path__ = []
        for key, value in attrs.items():
            setattr(item, key, value)
        modules[name] = item
        return item

    for name in (
        "sglang", "sglang.srt", "sglang.srt.layers",
        "sglang.srt.layers.attention",
        "sglang.srt.layers.attention.qsa",
        "sglang.srt.layers.rotary_embedding",
    ):
        module(name, package=True)

    def placeholder(*_args, **_kwargs):
        return None

    class Struct:
        def __init_subclass__(cls, **kwargs):
            kwargs.pop("frozen", None)
            super().__init_subclass__(**kwargs)

    module("msgspec", Struct=Struct)
    kernel_exports = (
        "average_pool_qsa_keys", "expand_qsa_block_indices", "qsa_fast_topk",
        "qsa_prefill_all_visible_indices", "qsa_pack_prefill_compressed_keys",
    )
    module("sglang.srt.layers.attention.qsa.kernel", **{
        name: placeholder for name in kernel_exports
    })
    module("sglang.srt.layers.attention.qsa.mqa",
           qsa_mqa_decode=placeholder, qsa_mqa_prefill=placeholder)
    module("sglang.srt.layers.attention.qsa.sparse_attn",
           _e4m3_bits_to_bf16=placeholder, _fa2_prefix_sum=placeholder)
    module("sglang.srt.layers.layernorm", GemmaRMSNorm=type("GemmaRMSNorm", (), {}))
    module("sglang.srt.layers.linear", ReplicatedLinear=type("ReplicatedLinear", (), {}))
    module("sglang.srt.layers.rotary_embedding.utils", apply_rotary_emb=placeholder)
    module("sglang.srt.layers.utils", MultiPlatformOp=type("MultiPlatformOp", (), {}))

    triton = module("triton", next_power_of_2=lambda value: 1 << (value - 1).bit_length())
    triton.jit = lambda function=None, **_kwargs: function
    language = module("triton.language", constexpr=object())
    triton.language = language
    return modules


def _exec_actual_source(path: Path, name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = "sglang.srt.layers.attention.qsa"
    code = compile(path.read_text(), str(path), "exec")
    exec(code, module.__dict__)
    return module


class ImportGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        # Some source-loader tests write .pyc beside payload files. Keep these
        # generated files out of the sealed patch tree before checking it.
        for path in PAYLOAD.rglob("*.pyc"):
            path.unlink()
        for path in sorted(PAYLOAD.rglob("__pycache__"), reverse=True):
            try:
                path.rmdir()
            except OSError:
                pass

    def test_all_payload_python_files_compile_to_scoped_output(self):
        files = payload_python_files()
        self.assertTrue(files)
        for source in files:
            relative = source.relative_to(PAYLOAD)
            bytecode = SCRATCH / relative.parent / (relative.name + ".pyc")
            bytecode.parent.mkdir(parents=True, exist_ok=True)
            py_compile.compile(str(source), cfile=str(bytecode), doraise=True)
            self.assertTrue(bytecode.is_file())
        self.assertFalse(any(PAYLOAD.rglob("*.pyc")))

    def test_probe_module_imports_without_runtime_or_gpu(self):
        source = ROOT / "tools/p2p_collective_probe.py"
        output = SCRATCH / "tools/p2p_collective_probe.pyc"
        output.parent.mkdir(parents=True, exist_ok=True)
        py_compile.compile(str(source), cfile=str(output), doraise=True)
        module = types.ModuleType("pair_split_p2p_collective_probe_test")
        module.__file__ = str(source)
        exec(compile(source.read_text(), str(source), "exec"), module.__dict__)
        self.assertEqual(module.PAIR_RANKS, [[0, 1], [2, 3]])
        self.assertTrue(callable(module._check_payloads))
        probe_source = source.read_text()
        self.assertIn("group.graph_capture() as context", probe_source)
        self.assertIn("torch.cuda.graph(graph, stream=context.stream)", probe_source)
        self.assertIn("group.all_to_all_single(receive_flat, send_flat)", probe_source)

        class FakePairGroup:
            device = torch.device("cpu")
            world_size = 2

            def __init__(self, global_rank):
                self.global_rank = global_rank
                self.pair = module.PAIR_RANKS[global_rank // 2]

            def all_gather(self, tensor, dim):
                self.assert_dim = dim
                base = torch.arange(512, dtype=torch.int64).view(1, -1).expand(3, -1)
                return torch.cat(
                    [base + source * 10_000 for source in self.pair], dim=dim
                )

            def all_to_all_single(self, output, input_tensor):
                self.assert_flat = input_tensor.ndim == 1
                rank = self.global_rank
                expected = torch.stack(
                    [
                        torch.full((32,), source * 16 + rank, dtype=torch.uint8)
                        for source in self.pair
                    ]
                ).reshape(-1)
                output.copy_(expected)

        fake_group = FakePairGroup(2)
        result = module._check_payloads(fake_group, 2, capture=False)
        self.assertEqual(result["int64_all_gather"], "pass")
        self.assertEqual(result["uint8_all_to_all"], "pass")
        self.assertEqual(fake_group.assert_dim, 1)
        self.assertTrue(fake_group.assert_flat)

    def test_payload_has_no_unbound_module_globals(self):
        failures = {}
        for path in payload_python_files():
            missing = missing_global_names(path.read_text(), str(path))
            if missing:
                failures[str(path.relative_to(PAYLOAD))] = sorted(missing)
        self.assertEqual(failures, {})

    def test_missing_os_regression_fixture_is_detected(self):
        source = "def run():\n    return os.environ.get('SGLANG_QSA_DCP')\n"
        self.assertEqual(missing_global_names(source, "missing_os_fixture.py"), {"os"})

    def test_actual_cpu_helper_module_imports_with_controlled_stubs(self):
        files = {
            path.relative_to(PAYLOAD).as_posix(): path
            for path in payload_python_files()
        }
        qsa = "sglang/srt/layers/attention/qsa/"
        stubs = _package_stubs()
        old_modules = {key: sys.modules.get(key) for key in stubs}
        try:
            sys.modules.update(stubs)
            loaded = {}
            for filename in (
                "dcp.py", "dcp_indexer.py", "dcp_indexer_kernels.py", "metadata.py",
                "dcp_kernels.py", "graph_metadata.py", "qsa_indexer.py",
            ):
                key = f"sglang.srt.layers.attention.qsa.{filename[:-3]}"
                loaded[filename] = _exec_actual_source(files[qsa + filename], key)
                sys.modules[key] = loaded[filename]
            self.assertTrue(callable(loaded["dcp_indexer.py"].gather_candidates))
            self.assertTrue(callable(loaded["dcp_indexer_kernels.py"].packed_indexer_scores))
            self.assertTrue(callable(loaded["qsa_indexer.py"].QSAIndexer))
            self.assertTrue(callable(loaded["qsa_indexer.py"].QSAIndexer.select_dcp_tokens))
            self.assertTrue(callable(loaded["graph_metadata.py"].launch_dcp_attention_metadata))
        finally:
            for key, old in old_modules.items():
                if old is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = old
            for name in (
                "sglang.srt.layers.attention.qsa.dcp",
                "sglang.srt.layers.attention.qsa.dcp_indexer",
                "sglang.srt.layers.attention.qsa.dcp_indexer_kernels",
                "sglang.srt.layers.attention.qsa.metadata",
                "sglang.srt.layers.attention.qsa.dcp_kernels",
                "sglang.srt.layers.attention.qsa.graph_metadata",
                "sglang.srt.layers.attention.qsa.qsa_indexer",
            ):
                sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
