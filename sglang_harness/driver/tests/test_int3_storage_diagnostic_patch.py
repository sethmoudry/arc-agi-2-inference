import contextlib
import ast
import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1] / "vendor"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


installer = load("int3_storage_installer", ROOT / "apply_int3_storage_diagnostic_patch.py")
diagnostic = load("int3_storage_diagnostic", ROOT / "int3_source/storage_diagnostic.py")


def load_real_buffer():
    source = (ROOT / "int3_source/int3_kernels.py").read_text()
    tree = ast.parse(source)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_buffer"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]),
                 "int3_kernels._buffer", "exec"), namespace)
    return namespace["_buffer"]


real_buffer = load_real_buffer()


def test_installer_is_idempotent_and_copies_helper():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        workspace = root / installer.WORKSPACE
        workspace.parent.mkdir(parents=True)
        source = (ROOT / "int3_source/workspace.py").read_text()
        workspace.write_text(source)
        installer.install(root)
        first = workspace.read_text()
        installer.install(root)
        assert workspace.read_text() == first
        assert installer.MARK in first
        assert first.index("_WORKSPACES[key] = ws") < first.index("run_native_storage_diagnostic(")
        assert (root / installer.HELPER).read_text() == installer.SOURCE_HELPER.read_text()
        compile(first, "workspace.py", "exec")
        compile((root / installer.HELPER).read_text(), "storage_diagnostic.py", "exec")


def test_reference_checks_compare_alias_and_chunk_paths_on_cpu():
    scheme = SimpleNamespace(
        _hidden_size=8, _intermediate_size=4, _local_experts=2,
        _params_dtype=torch.bfloat16,
    )
    layer = SimpleNamespace(
        _sglang_int3_scheme=scheme,
        w13_weight_packed=torch.empty(1, dtype=torch.int32),
        w2_weight_packed=torch.empty(1, dtype=torch.int32),
        w13_weight_scale=torch.empty(1),
        w2_weight_scale=torch.empty(1),
    )
    alias_calls = []

    def native(x, w13, w2, s13, s2, weights, ids, *, workspace, inplace,
               activation, global_num_experts):
        assert activation == "silu"
        assert global_num_experts == 2
        had_alias_views = "native_partial13" in workspace and "native_partial2" in workspace
        partial13 = real_buffer(workspace, "native_partial13", (1, ids.numel(), 8),
                                torch.float32, x.device)
        partial2 = real_buffer(workspace, "native_partial2", (1, ids.numel(), 8),
                               torch.float32, x.device)
        output = real_buffer(workspace, "native_output", (len(x), x.shape[1]),
                             x.dtype, x.device)
        if had_alias_views:
            alias_calls.append((id(workspace), len(x),
                                bool(getattr(workspace, "strict_capacity", False)),
                                partial13.data_ptr(), partial2.data_ptr(), output.data_ptr()))
        value = x + ids[:, :1].to(x.dtype).expand_as(x)
        if inplace:
            x.copy_(value)
            return x
        output.copy_(value)
        return output

    def chunked(fn, x, w13, w2, s13, s2, weights, ids, **kwargs):
        if x.shape[0] <= 512:
            return fn(x, w13, w2, s13, s2, weights, ids, **kwargs)
        result = x if kwargs["inplace"] else torch.empty_like(x)
        for start in range(0, x.shape[0], 512):
            end = min(start + 512, x.shape[0])
            part = fn(x[start:end], w13, w2, s13, s2,
                      weights[start:end], ids[start:end], **kwargs)
            if not kwargs["inplace"]:
                result[start:end].copy_(part)
        return result

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        diagnostic._run_reference_checks(
            layer, {}, topk=2, chunk_enabled=True, normal_inplace=False,
            native_fn=native, chunk_fn=chunked,
        )
    assert len(alias_calls) == 18
    assert all(partial13_ptr == partial2_ptr
               for _, _, _, partial13_ptr, partial2_ptr, _ in alias_calls)
    tail_calls = [call for call in alias_calls if call[1] in (1, 6)]
    assert len(tail_calls) == 4
    for workspace_id, _, strict, partial13_ptr, partial2_ptr, output_ptr in tail_calls:
        assert strict and partial13_ptr == partial2_ptr
        full_calls = [call for call in alias_calls if call[0] == workspace_id and call[1] == 512]
        assert full_calls
        assert any(call[3] == partial13_ptr and call[5] == output_ptr for call in full_calls)
    assert '"exact": true' in output.getvalue()
    assert '"rows": [513, 1030]' in output.getvalue()
