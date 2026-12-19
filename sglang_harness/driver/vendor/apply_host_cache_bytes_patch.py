"""Install byte-based HiCache sizing after the pair-split overlay.

Set SGLANG_HICACHE_BYTES_PER_RANK and SGLANG_HICACHE_MAMBA_SLOTS.
The slot count is usable checkpoints; the allocator adds one padding slot.
"""
from pathlib import Path
import argparse

HELPER = r'''"""Byte-based host cache budget and allocation receipt."""
import json
import os
import threading

GIB = 1 << 30

def memory_cap(limit, current, ranks):
    return max(0, (limit - current - 15 * GIB) // ranks - 256 * (1 << 20))

def select_bytes(request, limit, current, ranks):
    if ranks < 1 or limit <= 0 or current < 0:
        return None
    cap = memory_cap(limit, current, ranks)
    if request == "auto":
        return cap
    try:
        value = int(request)
    except (ValueError, TypeError):
        return None
    if value <= 0:
        return None
    return min(value, cap)

def snapshot():
    with open("/sys/fs/cgroup/memory.max", encoding="ascii") as f:
        limit = int(f.read().strip())
    with open("/sys/fs/cgroup/memory.current", encoding="ascii") as f:
        current = int(f.read().strip())
    return limit, current

def _checkpoint_slot_gauge(pool):
    """Read host allocator slot counts using CPU-side metadata only."""
    allocated = getattr(pool, "size", None)
    if type(allocated) is not int or allocated < 0:
        raise ValueError("Mamba host pool size is unavailable")
    available = None
    available_size = getattr(pool, "available_size", None)
    if callable(available_size):
        try:
            value = available_size()
            if type(value) is int:
                available = value
        except Exception:
            pass
    if available is None:
        free_slots = getattr(pool, "free_slots", None)
        if free_slots is None:
            raise ValueError("Mamba host free-slot metadata is unavailable")
        available = len(free_slots)
        released = getattr(pool, "num_release_slots", 0)
        if type(released) is not int:
            raise ValueError("Mamba host release-slot metadata is unavailable")
        available += released
    if available < 0 or available > allocated:
        raise ValueError("Mamba host available slots are outside the pool size")
    return {"mamba_checkpoint_allocated_slots": allocated,
            "mamba_checkpoint_available_slots": available,
            "mamba_checkpoint_used_slots": allocated - available}

def _counter_payload(info, mamba_pool):
    payload = dict(info)
    try:
        payload.update(_checkpoint_slot_gauge(mamba_pool))
    except Exception as exc:
        print("WARN hicache_bytes checkpoint slot gauge unavailable " + str(exc), flush=True)
    return payload

def shared_budget(group):
    """Select once on rank zero and broadcast before any pool allocation."""
    request = os.environ.get("SGLANG_HICACHE_BYTES_PER_RANK", "")
    try:
        import torch
        import torch.distributed as dist
        rank = dist.get_rank(group=group)
        ranks = dist.get_world_size(group=group)
        if rank == 0:
            try:
                limit, current = snapshot()
                selected = select_bytes(request, limit, current, ranks)
                values = [selected if selected is not None else -1, limit, current, ranks]
            except (OSError, ValueError) as exc:
                print("WARN hicache_bytes snapshot " + str(exc), flush=True)
                values = [-1, 0, 0, ranks]
        else:
            values = [0, 0, 0, 0]
        payload = torch.tensor(values, dtype=torch.int64, device="cpu")
        dist.broadcast(payload, src=dist.get_global_rank(group, 0), group=group)
        total, limit, current, ranks = map(int, payload.tolist())
    except Exception as exc:
        print("WARN hicache_bytes broadcast " + str(exc), flush=True)
        return None
    if total <= 0:
        print("WARN hicache_bytes invalid request or insufficient memory; using existing policy", flush=True)
        return None
    return {"bytes_per_rank": total, "cgroup_limit_bytes": limit,
            "cgroup_current_bytes": current, "ranks": ranks,
            "node_reserve_bytes": 15 * GIB, "rank_reserve_bytes": 256 * (1 << 20)}

def budget(device_pool, pool_class, shared):
    if shared is None:
        return None
    try:
        slots = int(os.environ.get("SGLANG_HICACHE_MAMBA_SLOTS", "128"))
    except ValueError:
        print("WARN hicache_bytes invalid checkpoint slots; using existing policy", flush=True)
        return None
    if slots < 1:
        print("WARN hicache_bytes invalid checkpoint slots; using existing policy", flush=True)
        return None
    cache = device_pool.mamba_cache
    per_slot = sum(t[0, 0].numel() * t.element_size() for t in cache.conv)
    per_slot += cache.temporal[0, 0].numel() * cache.temporal.element_size()
    per_slot *= device_pool.num_mamba_layers
    per_slot += sum(s.bytes_per_slot for s in pool_class._collect_slot_sibling_specs(device_pool))
    used = (slots + 1) * per_slot
    if used >= shared["bytes_per_rank"]:
        print("WARN hicache_bytes checkpoint budget exceeds total; using existing policy", flush=True)
        return None
    info = dict(shared, checkpoint_usable_slots=slots, checkpoint_allocated_slots=slots + 1,
                checkpoint_bytes=used, checkpoint_bytes_per_slot=per_slot,
                kv_bytes=shared["bytes_per_rank"] - used)
    print("SGLANG_FEATURE hicache_bytes " + json.dumps(info, sort_keys=True), flush=True)
    return info

def receipt(info, kv, mamba, draft, qsa):
    """Report tensor allocation and exposed slot bookkeeping after construction."""
    if info is None:
        return
    try:
        pools = {"target": kv, "mamba": mamba, "draft": draft, "qsa": qsa}
        data, book, sizes = {}, {}, {}
        for name, pool in pools.items():
            if pool is None:
                continue
            sizes[name] = {"physical_slots": pool.size, "pages": pool.page_num}
            if name == "qsa":
                data[name] = pool.page_num * pool.page_layout_bytes
            else:
                data[name] = pool.size * pool.size_per_token
            book[name] = sum(t.numel() * t.element_size() for t in
                             (getattr(pool, key, None) for key in ("mem_state", "free_slots", "slot_used"))
                             if t is not None)
        tensor_total = sum(data.values())
        bookkeeping_total = sum(book.values())
        actual_total = tensor_total + bookkeeping_total
        receipt_info = _counter_payload(
            dict(info, pools=sizes, tensor_bytes=data,
                 bookkeeping_bytes=book, actual_tensor_bytes=tensor_total,
                 actual_bookkeeping_bytes=bookkeeping_total,
                 actual_total_bytes=actual_total),
            mamba,
        )
        print("SGLANG_HICACHE_BYTES_RECEIPT " + json.dumps(receipt_info, sort_keys=True), flush=True)
        def report():
            while True:
                threading.Event().wait(60)
                current = _counter_payload(info, mamba)
                print("SGLANG_COUNTER hicache_bytes " + json.dumps(current, sort_keys=True), flush=True)
        threading.Thread(target=report, daemon=True).start()
        budget = int(info["bytes_per_rank"])
        if actual_total > budget:
            print("WARN hicache_bytes actual allocation exceeds budget "
                  + json.dumps({"actual_tensor_bytes": tensor_total,
                                "actual_bookkeeping_bytes": bookkeeping_total,
                                "actual_total_bytes": actual_total,
                                "bytes_per_rank": budget,
                                "excess_bytes": actual_total - budget}, sort_keys=True),
                  flush=True)
    except Exception as exc:
        print("WARN hicache_bytes receipt unavailable " + str(exc), flush=True)
'''

ASSEMBLER = 'sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py'
MAMBA = 'sglang/srt/mem_cache/pool_host/mamba.py'
MARK = '# host-cache-bytes overlay'
OLD = '''            kv_qsa_budget = get_memory().hicache_size - mamba_host_size
'''
NEW = '''            kv_qsa_budget = get_memory().hicache_size - mamba_host_size
            # host-cache-bytes overlay
            if os.environ.get("SGLANG_HICACHE_BYTES_PER_RANK"):
                from sglang.srt.mem_cache.host_cache_bytes import budget, shared_budget
                byte_plan = budget(mamba_pool, MambaPoolHost, shared_budget(params.tp_cache_group))
                if byte_plan is not None:
                    mamba_host_size = 1e-9
'''
TOKEN_OLD = '''            host_tokens = int(
                kv_qsa_budget
                * 1e9
                // bytes_per_host_token
            )
'''
TOKEN_NEW = '''            host_tokens = int(
                byte_plan["kv_bytes"] // bytes_per_host_token
                if byte_plan is not None else
                kv_qsa_budget * 1e9 // bytes_per_host_token
            )
'''
RECEIPT_OLD = '''    host_pool_group = HostPoolGroup(entries)
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        params.page_size,
'''
RECEIPT_NEW = '''    if byte_plan is not None:
        from sglang.srt.mem_cache.host_cache_bytes import receipt
        receipt(byte_plan, kv_host_pool, mamba_host_pool,
                draft_host_pool if split_qsa_mtp_host_pools else None,
                qsa_host_pool if qsa_pool is not None else None)
    host_pool_group = HostPoolGroup(entries)
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        params.page_size,
'''
INIT_OLD = '    kv_host_size, mamba_host_size = None, 0\n'
INIT_NEW = '    byte_plan = None\n' + INIT_OLD
ENABLE_OLD = '    if get_memory().hicache_size > 0:\n'
ENABLE_NEW = '    if get_memory().hicache_size > 0 or os.environ.get("SGLANG_HICACHE_BYTES_PER_RANK"):\n'
OLD_SIZE = '''        if host_size > 0:
            self.size = sync_fixed_hicache_size(
'''
NEW_SIZE = '''        # host-cache-bytes overlay
        byte_slots = os.environ.get("SGLANG_HICACHE_MAMBA_SLOTS", "128") if os.environ.get("SGLANG_HICACHE_BYTES_PER_RANK") else None
        if byte_slots and host_size == 1e-9:
            # The common code below adds one padding slot.
            self.size = int(byte_slots)
        elif host_size > 0:
            self.size = sync_fixed_hicache_size(
'''


def replace_once(path, old, new):
    source = path.read_text()
    if MARK in source:
        return
    if source.count(old) != 1:
        raise ValueError(f'Cannot install overlay in {path}: source point is absent or ambiguous')
    path.write_text(source.replace(old, new, 1))


def install(root):
    root = Path(root)
    assembler, mamba = root / ASSEMBLER, root / MAMBA
    source, pool_source = assembler.read_text(), mamba.read_text()
    if MARK not in pool_source and pool_source.count(OLD_SIZE) != 1:
        raise ValueError(f'Cannot install overlay in {mamba}: source point is absent or ambiguous')
    if MARK not in source:
        start = source.index('def build_hybrid_mamba_stack(')
        end = source.index('def build_hybrid_mamba_swa_stack(', start)
        section = source[start:end]
        for old in (OLD, TOKEN_OLD, RECEIPT_OLD, INIT_OLD, ENABLE_OLD):
            if section.count(old) != 1:
                raise ValueError(f'Cannot install overlay in {assembler}: source point is absent or ambiguous')
        section = section.replace(INIT_OLD, INIT_NEW, 1).replace(ENABLE_OLD, ENABLE_NEW, 1).replace(OLD, NEW, 1)
        section = section.replace(TOKEN_OLD, TOKEN_NEW, 1).replace(RECEIPT_OLD, RECEIPT_NEW, 1)
        source = source[:start] + section + source[end:]
    helper = root / 'sglang/srt/mem_cache/host_cache_bytes.py'
    helper.write_text(HELPER)
    if MARK not in pool_source:
        if 'import os\n' not in pool_source:
            pool_source = pool_source.replace('import logging\n', 'import logging\nimport os\n', 1)
        pool_source = pool_source.replace(OLD_SIZE, NEW_SIZE, 1)
        mamba.write_text(pool_source)
    assembler.write_text(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-root', required=True)
    install(parser.parse_args().runtime_root)
