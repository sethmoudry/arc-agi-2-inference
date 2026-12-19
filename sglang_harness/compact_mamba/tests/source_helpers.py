"""Load actual runtime functions without importing CUDA-only dependencies."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRT = ROOT / "patch/files/sglang/srt"
BASE = ROOT / "tests/fixtures/base/sglang/srt"
DEPENDENCIES = ROOT / "tests/fixtures/dependencies/sglang/srt"


def function(relative, name, namespace, owner=None, dependency=False):
    root = DEPENDENCIES if dependency else SRT
    path = root / relative
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if owner:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner)
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])), str(path), "exec"), namespace)
    return namespace[name]
