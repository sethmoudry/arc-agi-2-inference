"""CPU syntax and binding gate for the compact-Mamba Python payload."""

from __future__ import annotations

import builtins
import py_compile
import symtable
import types
import unittest
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "patch/files"


def _python_payload() -> list[Path]:
    return sorted(
        path
        for path in PAYLOAD.rglob("*.py")
        if "__pycache__" not in path.parts
    )


def _missing_globals(source: str, filename: str) -> set[str]:
    """Find module-global names used but never bound or supplied by builtins."""
    table = symtable.symtable(source, filename, "exec")
    module_names = {item.get_name() for item in table.get_symbols()}
    missing: set[str] = set()

    def visit(scope: symtable.SymbolTable) -> None:
        for item in scope.get_symbols():
            name = item.get_name()
            if (
                item.is_global()
                and name not in module_names
                and not hasattr(builtins, name)
            ):
                missing.add(name)
        for child in scope.get_children():
            visit(child)

    visit(table)
    return missing


class CompactMambaImportGateTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="compact_mamba_import_gate_")
        self.addCleanup(self.scratch.cleanup)

    def test_all_mamba_payload_python_files_compile_to_scoped_output(self):
        existing_bytecode = set(PAYLOAD.rglob("*.pyc"))
        files = _python_payload()
        self.assertTrue(files)
        for source in files:
            relative = source.relative_to(PAYLOAD)
            bytecode = Path(self.scratch.name) / relative.parent / (relative.name + ".pyc")
            bytecode.parent.mkdir(parents=True, exist_ok=True)
            py_compile.compile(str(source), cfile=str(bytecode), doraise=True)
            self.assertTrue(bytecode.is_file(), source)
        self.assertEqual(set(PAYLOAD.rglob("*.pyc")), existing_bytecode)

    def test_payload_has_no_unbound_module_globals(self):
        failures = {
            str(path.relative_to(PAYLOAD)): sorted(
                _missing_globals(path.read_text(), str(path))
            )
            for path in _python_payload()
        }
        failures = {path: names for path, names in failures.items() if names}
        self.assertEqual(failures, {})

    def test_actual_compact_policy_module_imports_without_sglang_or_cuda(self):
        source = PAYLOAD / "sglang/srt/mem_cache/mamba_compact.py"
        module = types.ModuleType("compact_mamba_policy_test")
        module.__file__ = str(source)
        exec(compile(source.read_text(), str(source), "exec"), module.__dict__)
        self.assertTrue(callable(module.compact_mamba_enabled))
        self.assertTrue(callable(module.reclaim_compact_mamba))

    def test_copy_gate_source_does_not_use_unscoped_import_side_effects(self):
        source = PAYLOAD / (
            "sglang/srt/mem_cache/unified_cache/components/mamba_component.py"
        )
        self.assertTrue(source.is_file())
        names = _missing_globals(source.read_text(), str(source))
        self.assertEqual(names, set())


if __name__ == "__main__":
    unittest.main()
