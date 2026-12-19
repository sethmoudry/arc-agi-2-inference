"""CPU tests for warning-only memory telemetry."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'host_memory_watch.py'
spec = importlib.util.spec_from_file_location('host_memory_watch', SCRIPT)
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def stat(parent, rss):
    fields = ['S', str(parent)] + ['0'] * 19 + [str(rss)]
    return '1 (process with spaces) ' + ' '.join(fields)


class MemoryWatchTests(unittest.TestCase):
    def test_snapshot_reads_cgroup_and_process_tree(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            proc, cg = base / 'proc', base / 'cg'
            write(proc / '10/stat', stat(1, 2))
            write(proc / '11/stat', stat(10, 3))
            write(proc / '12/stat', stat(1, 9))
            write(cg / 'memory.current', '900\n')
            write(cg / 'memory.max', '1000\n')
            write(cg / 'memory.stat', 'anon 400\nfile 300\nshmem 100\n')
            write(cg / 'memory.events', 'high 1\noom 0\n')
            row = watch.snapshot(10, proc=proc, cgroup=cg, page_size=4096)
            self.assertEqual(row['cgroup_levels'][0], {
                'current_bytes': 900, 'limit_bytes': 1000, 'anon_bytes': 400,
                'file_bytes': 300, 'shmem_bytes': 100, 'events': {'high': 1, 'oom': 0}})
            self.assertEqual(row['processes'], [{'pid': 10, 'rss_bytes': 8192},
                                                {'pid': 11, 'rss_bytes': 12288}])
            self.assertEqual(row['warnings'], [])

    def test_discovers_cgroup_and_ancestor_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            proc, mount = base / 'proc', base / 'mount'
            write(proc / '10/cgroup', '0::/group/child\n')
            write(proc / '10/mountinfo', f'1 0 0:1 /group {mount} rw - cgroup2 cgroup rw\n')
            write(proc / '10/stat', stat(1, 1))
            write(mount / 'child/memory.current', '50')
            write(mount / 'child/memory.max', 'max')
            write(mount / 'memory.current', '100')
            write(mount / 'memory.max', '120')
            row = watch.snapshot(10, proc=proc, page_size=4096)
            self.assertEqual([level['current_bytes'] for level in row['cgroup_levels']], [50, 100])
            self.assertIsNone(row['cgroup_levels'][0]['limit_bytes'])
            self.assertEqual(row['cgroup_levels'][1]['limit_bytes'], 120)

    def test_missing_linux_files_warn(self):
        with tempfile.TemporaryDirectory() as temp:
            row = watch.snapshot(7, proc=Path(temp) / 'missing', page_size=4096)
            self.assertEqual(row['cgroup_levels'], [])
            self.assertEqual(len(row['warnings']), 2)


if __name__ == '__main__':
    unittest.main()
