"""Read tensor addresses without copying tensor contents or running a model."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path

ANCHOR = '        ret["startup_time"] = self.startup_time\n'
INSERT = '''        if os.environ.get("SGLANG_POINTER_AUDIT") == "1":
            from sglang_int3.pointer_audit import scheduler_pointer_audit
            ret["pointer_audit"] = scheduler_pointer_audit(self)
'''


def compose_scheduler_source(source):
    if source.count(ANCHOR) != 1 or 'ret["pointer_audit"]' in source:
        raise RuntimeError('Pointer audit scheduler anchor differs')
    result = source.replace(ANCHOR, INSERT + ANCHOR, 1)
    ast.parse(result)
    return result


def tensor_metadata(name, tensor):
    return {'name': name, 'data_ptr': int(tensor.data_ptr()),
            'storage_ptr': int(tensor.untyped_storage().data_ptr()),
            'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
            'device': str(tensor.device)}


def model_pointers(model, expert=False):
    result = {}
    # Keep aliases visible. This reads only names and tensor metadata.
    for name, tensor in model.named_parameters(remove_duplicate=False):
        if 'embedding' not in result and ('embed_tokens' in name or 'word_embeddings' in name):
            result['embedding'] = tensor_metadata(name, tensor)
        if 'head' not in result and ('lm_head' in name or 'shared_head' in name):
            result['head'] = tensor_metadata(name, tensor)
    if expert:
        for name, module in model.named_modules():
            tensor = getattr(module, 'w13_weight_packed', None)
            if tensor is not None:
                result['expert'] = tensor_metadata(name + '.w13_weight_packed', tensor)
                break
    return result


def graph_pointers(runner):
    """Read captured input and output addresses. Do not read tensor values."""
    import torch
    rows = {}
    seen = set()

    def visit(name, value, depth):
        if torch.is_tensor(value):
            rows[name] = tensor_metadata(name, value)
            return
        if depth <= 0 or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, dict):
            for key, child in value.items():
                visit(name+'.'+str(key), child, depth-1)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(name+'.'+str(index), child, depth-1)
        elif hasattr(value, '__dict__'):
            for key, child in vars(value).items():
                if depth < 4 or any(term in key for term in ('buffer','input','output','position')):
                    visit(name+'.'+key,child,depth-1)

    if runner is not None:
        visit('graph',runner,4)
    return rows


def draft_model_for_audit(worker):
    # EAGLEWorkerV2 wraps EagleDraftWorker in _draft_worker. The inner
    # worker owns draft_runner. Older workers expose the runner directly.
    candidates = [getattr(worker, '_draft_worker', None), worker,
                  getattr(worker, 'draft_worker', None)]
    for candidate in candidates:
        if candidate is None:
            continue
        runner = getattr(candidate, 'draft_runner', None)
        if runner is None:
            runner = getattr(candidate, 'model_runner', None)
        model = getattr(runner, 'model', None)
        if model is not None:
            return model
    raise RuntimeError('Pointer audit cannot find the draft model runner')


def local_pointer_audit(scheduler):
    target = scheduler.tp_worker.model_runner.model
    draft = draft_model_for_audit(scheduler.draft_worker)
    row = {'target': model_pointers(target, expert=True),
           'draft': model_pointers(draft)}
    inner = getattr(scheduler.draft_worker, '_draft_worker', scheduler.draft_worker)
    row['graphs'] = {
        'draft_decode': graph_pointers(getattr(inner,'cuda_graph_runner',None)),
        'draft_extend': graph_pointers(getattr(inner,'cuda_graph_runner_for_draft_extend',None)),
        'target_verify': graph_pointers(getattr(scheduler.tp_worker.model_runner,'decode_cuda_graph_runner',None)),
    }
    for owner, name in [('draft', 'embedding'), ('draft', 'head'), ('target', 'expert')]:
        if name not in row[owner]:
            print('WARN pointer_audit missing '+owner+'.'+name,flush=True)
            row.setdefault('warnings',[]).append('missing '+owner+'.'+name)
    return row


def scheduler_pointer_audit(scheduler):
    import torch.distributed as dist
    group = scheduler.tp_cpu_group
    try:
        row = local_pointer_audit(scheduler)
    except Exception as exc:
        row = {'error': type(exc).__name__ + ': ' + str(exc)}
    row['rank'] = dist.get_rank()
    rows = [None] * dist.get_world_size(group=group)
    # All ranks must reach the collective, including a rank with missing data.
    dist.all_gather_object(rows, row, group=group)
    errors = [str(item['rank']) + ': ' + item['error'] for item in rows if 'error' in item]
    if errors:
        print('WARN pointer_audit incomplete: '+'; '.join(errors),flush=True)
    return {'schema': 'sglang.pointer_audit.v1', 'ranks': sorted(rows, key=lambda x: x['rank']),
            'warnings':errors}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scheduler', type=Path, required=True)
    p.add_argument('--helper', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    a = p.parse_args()
    before = a.scheduler.read_bytes()
    after = compose_scheduler_source(before.decode()).encode()
    helper = Path(__file__).read_bytes()
    digest = lambda data: hashlib.sha256(data).hexdigest()
    a.helper.parent.mkdir(parents=True, exist_ok=True)
    a.helper.write_bytes(helper)
    a.scheduler.write_bytes(after)
    rows = [{'path': str(a.scheduler), 'before_sha256': digest(before), 'after_sha256': digest(after)},
            {'path': str(a.helper), 'before_sha256': None, 'after_sha256': digest(helper)}]
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps({'schema': 'sglang.pointer_audit_patch.v1', 'files': rows}, indent=2)+'\n')
    print(json.dumps(rows))


if __name__ == '__main__':
    main()
