"""Exercise the actual LRU class and fixed slot allocator without torch."""
import ast
import ctypes
import heapq
from pathlib import Path
from types import SimpleNamespace as NS

FINAL = Path(__file__).resolve().parents[1] / 'src/final/vllm/v1/kv_offload/cpu'


def load_nodes(path, names, ns):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), str(path), 'exec'), ns)


def policy_classes():
    ns = dict(ctypes=ctypes, heapq=heapq, override=lambda f: f,
              CachePolicy=type('CachePolicy', (), {'__init__': lambda self, cache_capacity: setattr(self, 'cache_capacity', cache_capacity)}))
    load_nodes(FINAL/'policies/base.py', {'ChunkStatus'}, ns)
    load_nodes(FINAL/'policies/lru.py', {'LRUCachePolicy'}, ns)
    return ns['LRUCachePolicy'], ns['ChunkStatus']


def test_lru_preserves_pinned_and_protected_chunks():
    LRU, Chunk = policy_classes()
    policy = LRU(3)
    for i, key in enumerate(['a', 'b', 'pinned']):
        chunk = Chunk(i)
        chunk.ref_cnt = 1 if key == 'pinned' else 0
        policy.insert(key, chunk)
    policy.touch(['a'], None)
    assert [key for key, _ in policy.evict(1, set())] == ['b']
    assert policy.evict(1, {'a'}) is None
    assert set(policy.chunks) == {'a', 'pinned'}


def test_failed_lru_selection_keeps_all_entries():
    LRU, Chunk = policy_classes()
    policy = LRU(2)
    for i, key in enumerate(['old', 'new']):
        chunk = Chunk(i)
        chunk.ref_cnt = 0
        policy.insert(key, chunk)
    assert policy.evict(2, {'new'}) is None
    assert set(policy.chunks) == {'old', 'new'}
    assert [key for key, _ in policy.evict(1, set())] == ['old']


def test_fixed_allocator_reuses_slots_without_growth():
    _, Chunk = policy_classes()
    tree = ast.parse((FINAL/'manager.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CPUOffloadingManager')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in {'_allocate_chunks', '_free_chunk', '_get_num_free_chunks'}]
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    ns = dict(ChunkStatus=Chunk)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *methods], type_ignores=[])), 'allocator', 'exec'), ns)
    manager = NS(_num_chunks=2, _num_allocated_chunks=0, _free_list=[])
    chunks = ns['_allocate_chunks'](manager, ['a', 'b'])
    assert [c.chunk_id for c in chunks] == [0, 1]
    assert ns['_get_num_free_chunks'](manager) == 0
    for _ in range(100):
        ns['_free_chunk'](manager, chunks[0])
        chunks[0] = ns['_allocate_chunks'](manager, ['replacement'])[0]
        assert chunks[0].chunk_id == 0
        assert manager._num_allocated_chunks == 2
