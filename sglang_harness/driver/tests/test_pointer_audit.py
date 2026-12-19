import importlib.util
from pathlib import Path
from types import SimpleNamespace
import torch
import pytest

P = Path(__file__).resolve().parents[1] / 'vendor/pointer_audit.py'
SPEC = importlib.util.spec_from_file_location('pointer_audit_test', P)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.mark.parametrize("nested", [False, True])
def test_metadata_uses_existing_storage_and_preserves_aliases(nested):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(4, 3)
            self.lm_head = torch.nn.Linear(3, 4, bias=False)
            self.lm_head.weight = self.embed_tokens.weight
            self.register_buffer('w13_weight_packed', torch.ones(1, 2, 3, dtype=torch.int32))
        def forward(self, *args):
            raise AssertionError('No forward is allowed')
    model = Model()
    inner = SimpleNamespace(draft_runner=SimpleNamespace(model=model))
    # This wrapper matches clean EAGLEWorkerV2._draft_worker exactly.
    worker = SimpleNamespace(_draft_worker=inner) if nested else inner
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)),
                                draft_worker=worker)
    before = model.embed_tokens.weight.clone()
    first = audit.local_pointer_audit(scheduler)
    second = audit.local_pointer_audit(scheduler)
    assert first == second
    assert first['draft']['embedding']['data_ptr'] == model.embed_tokens.weight.data_ptr()
    assert first['draft']['head']['data_ptr'] == first['target']['embedding']['data_ptr']
    assert first['target']['expert']['data_ptr'] == model.w13_weight_packed.data_ptr()
    assert torch.equal(before, model.embed_tokens.weight)


def test_composer_is_flag_gated_and_rejects_reapplication():
    original = 'def f(self):\n' + audit.ANCHOR
    patched = audit.compose_scheduler_source(original)
    assert 'if os.environ.get("SGLANG_POINTER_AUDIT") == "1":' in patched
    assert patched.replace(audit.INSERT, '') == original
    with pytest.raises(RuntimeError):
        audit.compose_scheduler_source(patched)


def test_missing_draft_runner_fails_instead_of_emitting_empty_pointers():
    with pytest.raises(RuntimeError, match='cannot find the draft model runner'):
        audit.draft_model_for_audit(SimpleNamespace(_draft_worker=SimpleNamespace()))


def test_missing_draft_head_warns_without_stopping_diagnostics():
    model = torch.nn.Module()
    model.embed_tokens = torch.nn.Embedding(4, 3)
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)),
                                draft_worker=SimpleNamespace(_draft_worker=SimpleNamespace(
                                    draft_runner=SimpleNamespace(model=model))))
    row = audit.local_pointer_audit(scheduler)
    assert 'missing draft.head' in row['warnings']


def test_collective_reports_missing_rank_data_after_all_ranks_participate(monkeypatch):
    import torch.distributed as dist
    calls = []
    monkeypatch.setattr(audit, 'local_pointer_audit', lambda _: (_ for _ in ()).throw(
        RuntimeError('missing draft model')))
    monkeypatch.setattr(dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(dist, 'get_world_size', lambda group: 1)
    def gather(rows, row, group):
        calls.append(group)
        rows[0] = row
    monkeypatch.setattr(dist, 'all_gather_object', gather)
    row = audit.scheduler_pointer_audit(SimpleNamespace(tp_cpu_group='cpu-test-group'))
    assert row['warnings'] == ['0: RuntimeError: missing draft model']
    assert calls == ['cpu-test-group']


def test_graph_input_and_output_addresses_are_observed_without_forward():
    ids = torch.arange(32)
    output = torch.zeros(32, 7)
    runner = SimpleNamespace(buffers=SimpleNamespace(input_ids=ids),
                             output_buffers={32:SimpleNamespace(next_token_logits=output)})
    rows = audit.graph_pointers(runner)
    assert rows['graph.buffers.input_ids']['data_ptr'] == ids.data_ptr()
    assert rows['graph.output_buffers.32.next_token_logits']['data_ptr'] == output.data_ptr()
    assert torch.equal(ids,torch.arange(32))
    assert torch.count_nonzero(output)==0
