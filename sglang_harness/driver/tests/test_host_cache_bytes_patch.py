import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('host_bytes_installer', ROOT / 'driver/vendor/apply_host_cache_bytes_patch.py')
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)


class TestHostCacheBytes(unittest.TestCase):
    def test_install_is_idempotent_and_compiles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for rel, source in (
                (installer.ASSEMBLER, ROOT / 'pair_split/patch/files' / installer.ASSEMBLER),
                (installer.MAMBA, ROOT / 'compact_mamba/tests/fixtures/dependencies' / installer.MAMBA),
            ):
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(source, dst)
            installer.install(root)
            before = [(root / p).read_text() for p in (installer.ASSEMBLER, installer.MAMBA)]
            installer.install(root)
            self.assertEqual(before, [(root / p).read_text() for p in (installer.ASSEMBLER, installer.MAMBA)])
            for rel in (installer.ASSEMBLER, installer.MAMBA, 'sglang/srt/mem_cache/host_cache_bytes.py'):
                compile((root / rel).read_text(), rel, 'exec')

    def test_byte_budget_counts_state_and_slot_siblings(self):
        module = {}
        exec(installer.HELPER, module)
        class Cache:
            conv = [torch.zeros((2, 4, 3), dtype=torch.bfloat16)]
            temporal = torch.zeros((2, 4, 5), dtype=torch.bfloat16)
        class Device:
            num_mamba_layers = 2
            mamba_cache = Cache()
        class Spec:
            bytes_per_slot = 7
        class Pool:
            _collect_slot_sibling_specs = staticmethod(lambda _: [Spec()])
        with mock.patch.dict(os.environ, {'SGLANG_HICACHE_BYTES_PER_RANK': '1000', 'SGLANG_HICACHE_MAMBA_SLOTS': '10'}), mock.patch('threading.Thread'):
            plan = module['budget'](Device(), Pool, {'bytes_per_rank': 1000})
            self.assertEqual(plan['kv_bytes'], 571)
            self.assertEqual(plan['checkpoint_allocated_slots'], 11)
        with mock.patch.dict(os.environ, {'SGLANG_HICACHE_BYTES_PER_RANK': '100', 'SGLANG_HICACHE_MAMBA_SLOTS': '10'}):
            self.assertIsNone(module['budget'](Device(), Pool, {'bytes_per_rank': 100}))

    def test_128_usable_slots_include_one_padding_slot(self):
        module = {}
        exec(installer.HELPER, module)
        class Cache:
            conv = [torch.zeros((2, 4, 3), dtype=torch.bfloat16)]
            temporal = torch.zeros((2, 4, 5), dtype=torch.bfloat16)
        class Device:
            num_mamba_layers = 2
            mamba_cache = Cache()
        class Pool:
            _collect_slot_sibling_specs = staticmethod(lambda _: [])
        with mock.patch.dict(os.environ, {'SGLANG_HICACHE_MAMBA_SLOTS': '128'}), mock.patch('threading.Thread'):
            plan = module['budget'](Device(), Pool, {'bytes_per_rank': 100000})
            self.assertEqual(plan['checkpoint_usable_slots'], 128)
            self.assertEqual(plan['checkpoint_allocated_slots'], 129)
            self.assertEqual(plan['checkpoint_bytes'], 129 * 32)
        with mock.patch.dict(os.environ, {'SGLANG_HICACHE_MAMBA_SLOTS': 'invalid'}):
            self.assertIsNone(module['budget'](Device(), Pool, {'bytes_per_rank': 100000}))

    def test_selection_caps_units_and_invalid_values(self):
        module = {}
        exec(installer.HELPER, module)
        gib = 1 << 30
        limit = 200 * gib
        current = 100 * gib
        cap = (limit - current - 15 * gib) // 4 - 256 * (1 << 20)
        self.assertEqual(module['select_bytes']('auto', limit, current, 4), cap)
        self.assertEqual(module['select_bytes'](str(cap + 7), limit, current, 4), cap)
        self.assertEqual(module['select_bytes']('123456789', limit, current, 4), 123456789)
        self.assertIsNone(module['select_bytes']('bad', limit, current, 4))
        self.assertIsNone(module['select_bytes']('0', limit, current, 4))
        self.assertEqual(module['select_bytes']('auto', limit, limit, 4), 0)

    def test_fallback_when_snapshot_missing(self):
        module = {}
        exec(installer.HELPER, module)
        import torch.distributed as dist
        with mock.patch.object(dist, 'get_rank', return_value=0), mock.patch.object(dist, 'get_world_size', return_value=1), mock.patch.object(dist, 'get_global_rank', return_value=0), mock.patch.object(dist, 'broadcast'), mock.patch.dict(os.environ, {'SGLANG_HICACHE_BYTES_PER_RANK': 'auto'}), mock.patch.dict(module, {'snapshot': mock.Mock(side_effect=OSError('no cgroup'))}):
            self.assertIsNone(module['shared_budget'](None))

    def test_receipt_warns_when_actual_pool_bytes_exceed_budget(self):
        module = {}
        exec(installer.HELPER, module)
        class Pool:
            size = 10
            page_num = 10
            size_per_token = 12
            page_layout_bytes = 120
            mem_state = torch.zeros(10, dtype=torch.uint8)
            free_slots = torch.zeros(10, dtype=torch.int64)
            slot_used = torch.zeros(10, dtype=torch.uint8)
        output = []
        with mock.patch('builtins.print', side_effect=lambda *args, **kwargs: output.append(args[0])):
            module['receipt']({'bytes_per_rank': 100}, Pool(), None, None, None)
        self.assertTrue(any(line.startswith('SGLANG_HICACHE_BYTES_RECEIPT ') and
                            '"actual_tensor_bytes": 120' in line and
                            '"actual_bookkeeping_bytes": 100' in line for line in output))
        self.assertTrue(any(line.startswith('WARN hicache_bytes actual allocation exceeds budget ') and
                            '"actual_total_bytes": 220' in line and
                            '"excess_bytes": 120' in line for line in output))

    def test_minute_counter_reads_changing_mamba_pool_slots_after_receipt(self):
        module = {}
        exec(installer.HELPER, module)
        class MambaPool:
            size = 10
            page_num = 10
            size_per_token = 1
            num_release_slots = 0
            free_slots = torch.arange(8, dtype=torch.int64)
        pool = MambaPool()

        class StopReporter(Exception):
            pass

        waits = [0]
        class OneMinuteEvent:
            def wait(self, seconds):
                assert seconds == 60
                waits[0] += 1
                if waits[0] == 1:
                    pool.free_slots = torch.arange(3, dtype=torch.int64)
                    return
                raise StopReporter()

        class InlineThread:
            def __init__(self, target, daemon):
                self.target = target
                assert daemon is True
            def start(self):
                try:
                    self.target()
                except StopReporter:
                    pass

        output = []
        with mock.patch('builtins.print', side_effect=lambda *args, **kwargs: output.append(args[0])), \
             mock.patch('threading.Event', OneMinuteEvent), \
             mock.patch('threading.Thread', InlineThread):
            module['receipt']({'bytes_per_rank': 1000}, None, pool, None, None)

        receipt = next(line for line in output if line.startswith('SGLANG_HICACHE_BYTES_RECEIPT '))
        receipt = __import__('json').loads(receipt.removeprefix('SGLANG_HICACHE_BYTES_RECEIPT '))
        self.assertEqual(receipt['mamba_checkpoint_available_slots'], 8)
        self.assertEqual(receipt['mamba_checkpoint_used_slots'], 2)
        counter = next(line for line in output if line.startswith('SGLANG_COUNTER hicache_bytes '))
        counter = __import__('json').loads(counter.removeprefix('SGLANG_COUNTER hicache_bytes '))
        self.assertEqual(counter['mamba_checkpoint_allocated_slots'], 10)
        self.assertEqual(counter['mamba_checkpoint_available_slots'], 3)
        self.assertEqual(counter['mamba_checkpoint_used_slots'], 7)

    def test_slot_gauge_falls_back_to_free_slot_metadata_and_warns_if_missing(self):
        module = {}
        exec(installer.HELPER, module)
        class FreeListPool:
            size = 10
            free_slots = [1, 2, 3]
            num_release_slots = 2
        self.assertEqual(module['_checkpoint_slot_gauge'](FreeListPool()), {
            'mamba_checkpoint_allocated_slots': 10,
            'mamba_checkpoint_available_slots': 5,
            'mamba_checkpoint_used_slots': 5,
        })

        class BrokenPool:
            size = 10
            def available_size(self):
                raise RuntimeError('allocator metadata unavailable')
        output = []
        with mock.patch('builtins.print', side_effect=lambda *args, **kwargs: output.append(args[0])):
            payload = module['_counter_payload']({'checkpoint_usable_slots': 9}, BrokenPool())
        self.assertEqual(payload, {'checkpoint_usable_slots': 9})
        self.assertTrue(any(line.startswith('WARN hicache_bytes checkpoint slot gauge unavailable ')
                            for line in output))

if __name__ == '__main__':
    unittest.main()
