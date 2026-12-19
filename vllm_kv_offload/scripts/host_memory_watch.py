#!/usr/bin/env python3
"""Print warning-only Linux memory telemetry once per minute."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def read_text(path: Path) -> str | None:
    try:
        return path.read_text()
    except (OSError, UnicodeError):
        return None


def number(path: Path) -> int | None:
    try:
        return int(read_text(path) or '')
    except ValueError:
        return None


def pairs(path: Path) -> dict[str, int]:
    result = {}
    for line in (read_text(path) or '').splitlines():
        fields = line.split()
        if len(fields) >= 2:
            try:
                result[fields[0]] = int(fields[1])
            except ValueError:
                pass
    return result


def cgroup_location(pid: int, proc: Path = Path('/proc')) -> tuple[Path, Path] | None:
    """Find the cgroup v2 directory and its visible mount boundary."""
    relative = None
    for line in (read_text(proc / str(pid) / 'cgroup') or '').splitlines():
        fields = line.split(':', 2)
        if len(fields) == 3 and fields[:2] == ['0', '']:
            relative = Path(fields[2])
            break
    if relative is None:
        return None
    for line in (read_text(proc / str(pid) / 'mountinfo') or '').splitlines():
        left, sep, right = line.partition(' - ')
        fields = left.split()
        if not sep or not right.startswith('cgroup2 ') or len(fields) < 5:
            continue
        root = Path(fields[3].replace('\\040', ' '))
        mount = Path(fields[4].replace('\\040', ' '))
        try:
            return mount / relative.relative_to(root), mount
        except ValueError:
            continue
    return None


def process_stat(path: Path, page_size: int) -> tuple[int, int] | None:
    text = read_text(path)
    if not text or ')' not in text:
        return None
    fields = text[text.rfind(')') + 1:].split()
    try:
        return int(fields[1]), int(fields[21]) * page_size
    except (ValueError, IndexError):
        return None


def process_tree(root_pid: int, proc: Path = Path('/proc'), page_size: int | None = None) -> list[dict]:
    page_size = page_size or os.sysconf('SC_PAGE_SIZE')
    try:
        entries = list(proc.iterdir())
    except OSError:
        return []
    data = {}
    for entry in entries:
        if entry.name.isdigit():
            stat = process_stat(entry / 'stat', page_size)
            if stat is not None:
                data[int(entry.name)] = stat
    selected = {root_pid}
    while True:
        expanded = selected | {pid for pid, (parent, _) in data.items() if parent in selected}
        if expanded == selected:
            break
        selected = expanded
    return [{'pid': pid, 'rss_bytes': data[pid][1]} for pid in sorted(selected) if pid in data]


def snapshot(root_pid: int, proc: Path = Path('/proc'), cgroup: Path | None = None,
             page_size: int | None = None) -> dict:
    """Return facts. A cgroup override supports fixtures and alternate mounts."""
    warnings = []
    location = (cgroup, cgroup) if cgroup is not None else cgroup_location(root_pid, proc)
    levels = []
    if location is None:
        warnings.append('cgroup v2 memory data unavailable')
    else:
        current, boundary = location
        while True:
            used = number(current / 'memory.current')
            if used is not None:
                stats = pairs(current / 'memory.stat')
                levels.append({'current_bytes': used, 'limit_bytes': number(current / 'memory.max'),
                               'anon_bytes': stats.get('anon'), 'file_bytes': stats.get('file'),
                               'shmem_bytes': stats.get('shmem'), 'events': pairs(current / 'memory.events')})
            if current == boundary or boundary not in current.parents:
                break
            current = current.parent
        if not levels:
            warnings.append('cgroup v2 memory data unavailable')
    processes = process_tree(root_pid, proc, page_size)
    if not processes:
        warnings.append('process RSS data unavailable')
    return {'cgroup_levels': levels, 'processes': processes, 'warnings': warnings}


def eastern_time() -> str:
    now = datetime.now(timezone.utc)
    try:
        return now.astimezone(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M:%S %Z')
    except ZoneInfoNotFoundError:
        march = datetime(now.year, 3, 1, tzinfo=timezone.utc)
        november = datetime(now.year, 11, 1, tzinfo=timezone.utc)
        start = datetime(now.year, 3, 8 + (6 - march.weekday()) % 7, 7, tzinfo=timezone.utc)
        end = datetime(now.year, 11, 1 + (6 - november.weekday()) % 7, 6, tzinfo=timezone.utc)
        offset, label = (-4, 'EDT') if start <= now < end else (-5, 'EST')
        return now.astimezone(timezone(timedelta(hours=offset), label)).strftime('%Y-%m-%d %H:%M:%S %Z')


def emit(root_pid: int) -> None:
    try:
        data = snapshot(root_pid)
        data['time'] = eastern_time()
        print('HOST_MEMORY ' + json.dumps(data, separators=(',', ':')), flush=True)
    except Exception as exc:
        try:
            print('HOST_MEMORY ' + json.dumps({'time': eastern_time(), 'warning': type(exc).__name__}), flush=True)
        except (OSError, BrokenPipeError):
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root-pid', type=int, default=os.getppid(), help='server process ID')
    parser.add_argument('--interval', type=float, default=60, help='seconds between samples')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    try:
        while True:
            emit(args.root_pid)
            if args.once:
                return
            time.sleep(max(1, args.interval))
    except KeyboardInterrupt:
        return


if __name__ == '__main__':
    main()
