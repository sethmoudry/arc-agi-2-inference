"""Opt-in measured host-memory policy. All arithmetic uses bytes.

The cgroup file-cache credit is an estimate. It is not a memory guarantee.
Only inactive file pages are candidates. Shared, dirty, and writeback pages
receive no credit. A missing required counter gives zero credit.
"""
from __future__ import annotations

from fractions import Fraction
import json
import os
from pathlib import Path
import re

GIB = 1 << 30
POLICY = "SGLANG_HICACHE_TOTAL_HOST_BUDGET"


def warning(message):
    print("INPUT_WARNING measured_host_budget " + message, flush=True)


def enabled():
    return os.environ.get(POLICY) == "measured"


def _integer(value, default, name):
    try:
        result = int(value)
        if result < 0:
            raise ValueError("negative value")
        return result
    except (TypeError, ValueError, OverflowError):
        warning("invalid " + name + "; using default")
        return default


def _fraction(value):
    try:
        result = Fraction(str(value))
        if not 0 <= result <= 1:
            raise ValueError("outside [0,1]")
        return result
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        warning("invalid checkpoint fraction; using 0.5")
        return Fraction(1, 2)


def file_cache_credit(stats, version, mode="conservative"):
    """Return a conservative estimate, or null when counters are incomplete."""
    if mode == "none":
        return {"reclaimable_file_bytes": 0, "file_cache_accounting_supported": True,
                "file_cache_counters": None, "file_cache_reason": "disabled"}
    if mode != "conservative":
        warning("invalid file cache mode; using none")
        return file_cache_credit(stats, version, "none")
    names = ("file", "inactive_file", "shmem", "file_dirty", "file_writeback")
    if version == 1:
        # Hierarchical totals must not be mixed with local counters.
        prefix = "total_" if "total_cache" in stats else ""
        names = tuple(prefix + key for key in ("cache", "inactive_file", "shmem", "dirty", "writeback"))
    values = [stats.get(key) for key in names]
    if any(type(value) is not int or value < 0 for value in values):
        return {"reclaimable_file_bytes": None, "file_cache_accounting_supported": False,
                "file_cache_counters": dict(zip(names, values)),
                "file_cache_reason": "missing or invalid clean inactive file counters"}
    file_bytes, inactive, shmem, dirty, writeback = values
    credit = max(0, min(file_bytes, inactive) - shmem - dirty - writeback)
    return {"reclaimable_file_bytes": credit, "file_cache_accounting_supported": True,
            "file_cache_counters": dict(zip(names, values)),
            "file_cache_reason": "inactive file minus shared, dirty, and writeback pages"}


def _read_stats(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        key, raw = line.split()
        values[key] = int(raw)
    return values


def _unescape_mount(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def cgroup_locations(proc_root="/proc", cgroup_root="/sys/fs/cgroup"):
    """Resolve the current memory cgroup, including namespaced mount roots."""
    proc_root = Path(proc_root)
    try:
        memberships = []
        for line in (proc_root / "self/cgroup").read_text().splitlines():
            _, controllers, member = line.split(":", 2)
            if not controllers or "memory" in controllers.split(","):
                memberships.append((2 if not controllers else 1, member))
        result = []
        for line in (proc_root / "self/mountinfo").read_text().splitlines():
            before, after = line.split(" - ", 1)
            fields, fs = before.split(), after.split()
            version = 2 if fs[0] == "cgroup2" else 1 if fs[0] == "cgroup" else None
            if version is None or (version == 1 and "memory" not in fs[2].split(",")):
                continue
            root, mount = map(_unescape_mount, (fields[3], fields[4]))
            for member_version, member in memberships:
                if version != member_version or ".." in Path(member).parts:
                    continue
                # A cgroup namespace can expose '/' at a non-root mount root.
                if member == "/":
                    relative = Path(".")
                else:
                    try:
                        relative = Path(member).relative_to(root)
                    except ValueError:
                        continue
                result.append((version, Path(mount) / relative, Path(mount)))
        if result:
            return result
    except (OSError, ValueError, IndexError):
        pass
    root = Path(cgroup_root)
    return [(2, root, root), (1, root / "memory", root / "memory"), (1, root, root)]


def memory_snapshot(*, proc_root="/proc", cgroup_root="/sys/fs/cgroup", mode="conservative"):
    """Read every finite ancestor bound and the host availability bound."""
    warnings, boundaries, seen, hidden_limits = [], [], set(), []
    host = {}
    try:
        for line in (Path(proc_root) / "meminfo").read_text().splitlines():
            key, raw = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable"):
                host[key] = int(raw.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        warnings.append("host MemAvailable is unavailable")
    for version, leaf, mount in cgroup_locations(proc_root, cgroup_root):
        current_path = leaf
        while current_path == mount or mount in current_path.parents:
            identity = (version, str(current_path))
            if identity not in seen:
                seen.add(identity)
                limit_name = "memory.max" if version == 2 else "memory.limit_in_bytes"
                usage_name = "memory.current" if version == 2 else "memory.usage_in_bytes"
                try:
                    raw = (current_path / limit_name).read_text().strip()
                    # v1 uses an aligned LONG_MAX sentinel for an unbounded group.
                    limit = None if raw == "max" else int(raw)
                    if limit is not None and limit < 0:
                        raise ValueError("negative cgroup limit")
                    try:
                        stats = _read_stats(current_path / "memory.stat")
                    except (OSError, ValueError):
                        stats = {}
                    effective = stats.get("hierarchical_memory_limit") if version == 1 else None
                    if (type(effective) is int and 0 <= effective < (1 << 60)
                            and (limit is None or effective < limit)):
                        hidden_limits.append((current_path, effective))
                    if limit is not None and 0 <= limit < (1 << 60):
                        try:
                            current = int((current_path / usage_name).read_text().strip())
                            if current < 0:
                                raise ValueError("negative cgroup usage")
                        except (OSError, ValueError):
                            warnings.append(str(current_path) + ": usage unavailable; selecting zero")
                            boundaries.append(dict(cgroup_version=version, path=str(current_path),
                                limit_bytes=limit, current_bytes=None, reclaimable_file_bytes=None,
                                file_cache_accounting_supported=False, file_cache_counters=None,
                                file_cache_reason="cgroup usage unavailable"))
                            current = None
                        credit = file_cache_credit(stats, version, mode)
                        if not credit["file_cache_accounting_supported"]:
                            warnings.append(str(current_path) + ": " + credit["file_cache_reason"])
                        if current is not None:
                            boundaries.append(dict(cgroup_version=version, path=str(current_path),
                                limit_bytes=limit, current_bytes=current, **credit))
                except (OSError, ValueError):
                    if (current_path / limit_name).exists() or (current_path / usage_name).exists():
                        warnings.append(str(current_path) + ": memory limit unavailable; selecting zero")
                        boundaries.append(dict(cgroup_version=version, path=str(current_path),
                            limit_bytes=None, current_bytes=None, reclaimable_file_bytes=None,
                            file_cache_accounting_supported=False, file_cache_counters=None,
                            file_cache_reason="cgroup memory limit unavailable"))
            if current_path == mount:
                break
            current_path = current_path.parent
    for path, effective in hidden_limits:
        visible = any(row["cgroup_version"] == 1 and row["limit_bytes"] is not None
                      and row["limit_bytes"] <= effective
                      and (Path(row["path"]) == path or Path(row["path"]) in path.parents)
                      for row in boundaries)
        if not visible:
            warnings.append(str(path) + ": tighter ancestor limit has no visible usage; selecting zero")
            boundaries.append(dict(cgroup_version=1, path=str(path) + ":hierarchical_memory_limit",
                limit_bytes=effective, current_bytes=None, reclaimable_file_bytes=None,
                file_cache_accounting_supported=False, file_cache_counters=None,
                file_cache_reason="ancestor usage unavailable"))
    available, total = host.get("MemAvailable"), host.get("MemTotal")
    if available is not None and total is not None and 0 <= available <= total:
        boundaries.append(dict(cgroup_version=None, path="/proc/meminfo",
            limit_bytes=total, current_bytes=total - available,
            reclaimable_file_bytes=0, file_cache_accounting_supported=True,
            file_cache_counters=None, file_cache_reason="MemAvailable already includes reclaimable memory"))
    if not boundaries:
        warnings.append("no usable memory bound; selecting zero")
    return {"boundaries": boundaries, "warnings": warnings,
            "host_available_bytes": available, "file_cache_mode": mode}


def select_total_budget(snapshot, ranks, *, request="auto", node_reserve=28 * GIB,
                        rank_reserve=256 * (1 << 20)):
    """Apply limits first. This function does not divide KV and checkpoints."""
    if type(ranks) is not int or ranks < 1:
        warning("invalid rank count; selecting zero")
        ranks = 1
        snapshot = dict(snapshot, boundaries=[])
    rows = []
    for boundary in snapshot.get("boundaries", []):
        credit = boundary.get("reclaimable_file_bytes")
        # Null accounting never becomes credited memory.
        credit = 0 if credit is None else credit
        current = boundary["current_bytes"]
        credit = min(max(0, credit), current) if current is not None else 0
        available = max(0, boundary["limit_bytes"] - current + credit) if current is not None else 0
        cap = max(0, (available - node_reserve) // ranks - rank_reserve)
        rows.append(dict(boundary, credited_file_bytes=credit, available_before_reserve_bytes=available,
                         cap_bytes_per_rank=cap))
    limiting = min(rows, key=lambda row: row["cap_bytes_per_rank"]) if rows else None
    cap = limiting["cap_bytes_per_rank"] if limiting else 0
    if request != "auto":
        requested = _integer(request, 0, "bytes per rank")
        cap = min(cap, requested)
    return {"host_budget_policy": "measured", "bytes_per_rank": cap, "ranks": ranks,
            "cgroup_limit_bytes": limiting["limit_bytes"] if limiting else None,
            "cgroup_current_bytes": limiting["current_bytes"] if limiting else None,
            "limiting_memory_path": limiting["path"] if limiting else None,
            "memory_bounds": rows, "host_available_bytes": snapshot.get("host_available_bytes"),
            "node_reserve_bytes": node_reserve, "rank_reserve_bytes": rank_reserve,
            "file_cache_mode": snapshot.get("file_cache_mode"),
            "accounting_supported": bool(rows) and all(row["current_bytes"] is not None for row in rows),
            "file_cache_accounting_supported": (all(row["file_cache_accounting_supported"] for row in rows
                if row["cgroup_version"] is not None) if any(row["cgroup_version"] is not None for row in rows) else None),
            "accounting_warnings": snapshot.get("warnings", [])}


def shared_budget(group):
    """Read once on rank zero. Broadcast the complete ledger before allocation."""
    if not enabled():
        from sglang.srt.mem_cache.host_cache_bytes import shared_budget as legacy
        return legacy(group)
    try:
        import torch.distributed as dist
        rank, ranks = dist.get_rank(group=group), dist.get_world_size(group=group)
        payload = [None]
        if rank == 0:
            mode = os.environ.get("SGLANG_HICACHE_FILE_CACHE_RECLAIM", "conservative")
            if mode not in ("none", "conservative"):
                warning("invalid file cache mode; using none")
                mode = "none"
            snapshot = memory_snapshot(mode=mode)
            payload[0] = select_total_budget(snapshot, ranks,
                request=os.environ.get("SGLANG_HICACHE_BYTES_PER_RANK", "auto"),
                node_reserve=_integer(os.environ.get("SGLANG_HICACHE_HOST_RESERVE_BYTES", 28 * GIB), 28 * GIB, "host reserve"),
                rank_reserve=_integer(os.environ.get("SGLANG_HICACHE_RANK_RESERVE_BYTES", 256 * (1 << 20)), 256 * (1 << 20), "rank reserve"))
        dist.broadcast_object_list(payload, src=dist.get_global_rank(group, 0), group=group)
        result = payload[0]
        if not isinstance(result, dict):
            raise ValueError("missing broadcast ledger")
    except Exception as exc:
        warning("budget broadcast failed; selecting zero: " + str(exc))
        result = select_total_budget({"boundaries": [], "warnings": ["budget broadcast failed"]}, 1)
    for message in result["accounting_warnings"]:
        warning(message)
    # Zero never requests ratio-based allocation under this policy.
    os.environ["SGLANG_HICACHE_RESPECT_ZERO_BUDGET"] = "1"
    print("SGLANG_HOST_MEMORY_LEDGER " + json.dumps(result, sort_keys=True), flush=True)
    return result


def divide_budget(cap, bytes_per_slot, requested_slots, fraction, *,
                  page_data_bytes, page_tokens, pool_count):
    """Fit checkpoint padding, KV padding, and initial slot metadata together."""
    cap = max(0, int(cap))
    fraction = _fraction(fraction)
    if min(bytes_per_slot, page_data_bytes, page_tokens, pool_count) <= 0:
        raise ValueError("invalid pool geometry")
    # HostKVCache has uint8 mem_state, int64 free_slots, and bool slot_used.
    page_bookkeeping = 10 * page_tokens * pool_count
    page_total = page_data_bytes + page_bookkeeping
    slot_total = bytes_per_slot + 9  # Mamba has uint8 mem_state and int64 free_slots.
    checkpoint_cap = min(cap * fraction.numerator // fraction.denominator, max(0, cap - page_total))
    allocated = min(max(0, requested_slots) + 1, checkpoint_cap // slot_total)
    # One padding slot alone provides no reusable checkpoint.
    if allocated < 2 or requested_slots == 0:
        allocated = 0
    checkpoint_total = allocated * slot_total
    pages = max(1, (cap - checkpoint_total) // page_total)
    modeled = checkpoint_total + pages * page_total
    return {"checkpoint_fraction": str(fraction), "checkpoint_usable_slots": max(0, allocated - 1),
            "checkpoint_allocated_slots": allocated, "checkpoint_bytes": allocated * bytes_per_slot,
            "checkpoint_bytes_per_slot": bytes_per_slot, "checkpoint_bookkeeping_bytes": allocated * 9,
            "checkpoint_share_ceiling_bytes": checkpoint_cap,
            "kv_bytes": pages * page_data_bytes, "kv_bookkeeping_bytes": pages * page_bookkeeping,
            "kv_pages": pages, "kv_page_data_bytes": page_data_bytes, "kv_page_tokens": page_tokens,
            "kv_padding_reserved_bytes": page_total, "kv_pool_count": pool_count,
            "modeled_allocation_bytes": modeled, "allocation_feasible": modeled <= cap,
            "minimum_allocation_shortfall_bytes": max(0, modeled - cap),
            "unallocated_bytes": max(0, cap - modeled)}


def budget(device_pool, pool_class, shared):
    if not enabled() or not shared or shared.get("host_budget_policy") != "measured":
        from sglang.srt.mem_cache.host_cache_bytes import budget as legacy
        return legacy(device_pool, pool_class, shared)
    cache = device_pool.mamba_cache
    per_slot = sum(t[0, 0].numel() * t.element_size() for t in cache.conv)
    per_slot += cache.temporal[0, 0].numel() * cache.temporal.element_size()
    per_slot *= device_pool.num_mamba_layers
    per_slot += sum(spec.bytes_per_slot for spec in pool_class._collect_slot_sibling_specs(device_pool))
    return dict(shared, checkpoint_bytes_per_slot=per_slot, kv_bytes=0,
        checkpoint_requested_slots=_integer(os.environ.get("SGLANG_HICACHE_MAMBA_SLOTS", "256"), 0, "checkpoint slots"))


def fit_host_tokens(info, *, bytes_per_host_token, logical_page_tokens, pool_count):
    """Select whole pages. Stay inside each page to avoid GB float boundaries."""
    try:
        page_bytes = Fraction(str(bytes_per_host_token)) * logical_page_tokens
        page_bytes = (page_bytes.numerator + page_bytes.denominator - 1) // page_bytes.denominator
        plan = divide_budget(info["bytes_per_rank"], info["checkpoint_bytes_per_slot"],
            info["checkpoint_requested_slots"], os.environ.get("SGLANG_HICACHE_CHECKPOINT_FRACTION", "0.5"),
            page_data_bytes=page_bytes, page_tokens=logical_page_tokens, pool_count=pool_count)
        info.update(plan)
        pages = plan["kv_pages"]
        tokens = (pages - 1) * logical_page_tokens + logical_page_tokens // 2 if pages > 1 else 0
    except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError) as exc:
        warning("unsupported pool geometry; selecting zero: " + str(exc))
        info.update(allocation_feasible=None, modeled_allocation_bytes=None,
                    checkpoint_allocated_slots=0, checkpoint_usable_slots=0, kv_bytes=0,
                    allocation_unsupported_reason=str(exc))
        tokens = 0
    os.environ["SGLANG_HICACHE_MAMBA_SLOTS"] = str(info["checkpoint_allocated_slots"] - 1)
    os.environ["SGLANG_HICACHE_RESPECT_ZERO_BUDGET"] = "1"
    info["requested_host_tokens"] = tokens
    if info.get("allocation_feasible") is False:
        warning("mandatory KV padding exceeds the selected budget")
    print("SGLANG_FEATURE hicache_bytes " + json.dumps(info, sort_keys=True), flush=True)
    return tokens
