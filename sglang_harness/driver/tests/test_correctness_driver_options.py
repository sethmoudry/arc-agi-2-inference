import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('host_driver_under_test', ROOT / 'host_driver.py')
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


class CorrectnessDriverOptionTests(unittest.TestCase):
    def temp_root(self, temp):
        root = Path(temp).resolve()
        (root / 'receipts').mkdir()
        (root / 'inputs').mkdir()
        (root / 'receipts/runtime_config.json').write_text(
            json.dumps({'python': 'python3', 'env': {}}))
        (root / 'inputs/correctness_short_text_media_stripped.jsonl').write_text('{}\n')
        return root

    def test_noise_stage_passes_root_relative_short_case_overrides(self):
        args = SimpleNamespace(action='noise', name='short_noise', churn=24,
                               correctness_cases=3, correctness_min_context=1,
                               correctness_max_context=20000,
                               correctness_histories='inputs/correctness_short_text_media_stripped.jsonl',
                               noise_result_name='short_noise_result.json',
                               noise_dir='unused', review_source=None)
        with tempfile.TemporaryDirectory() as temp:
            root = self.temp_root(temp)
            with patch.object(driver, 'ROOT', root), \
                 patch.object(driver.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run, \
                 patch.object(driver, 'stamp'):
                driver.correctness(args)
        argv = run.call_args.args[0]
        self.assertIn('--histories', argv)
        self.assertEqual(argv[argv.index('--histories') + 1],
                         str(root / args.correctness_histories))
        for flag, value in (('--cases', '3'), ('--min-context', '1'),
                            ('--max-context', '20000'),
                            ('--noise-result-name', 'short_noise_result.json')):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_compare_stage_reads_custom_noise_receipt(self):
        args = SimpleNamespace(action='compare', name='short_compare', churn=24,
                               correctness_cases=3, correctness_min_context=1,
                               correctness_max_context=20000, correctness_histories=None,
                               noise_result_name='short_noise_result.json',
                               noise_dir='short_noise', review_source=None)
        with tempfile.TemporaryDirectory() as temp:
            root = self.temp_root(temp)
            with patch.object(driver, 'ROOT', root), \
                 patch.object(driver.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run, \
                 patch.object(driver, 'stamp'):
                driver.correctness(args)
        argv = run.call_args.args[0]
        self.assertEqual(argv[argv.index('--noise-result') + 1],
                         str(root / 'results/short_noise/short_noise_result.json'))
        self.assertEqual(argv[argv.index('--prepared') + 1],
                         str(root / 'results/short_noise/prepared_cases.json'))

    def test_host_stage_can_opt_in_to_shared_churn(self):
        args = SimpleNamespace(action='host', name='short_host', churn=24,
                               correctness_cases=3, correctness_min_context=1,
                               correctness_max_context=20000, correctness_histories=None,
                               noise_result_name='short_noise_result.json',
                               noise_dir='short_noise', review_source=None,
                               shared_host_churn=True)
        with tempfile.TemporaryDirectory() as temp:
            root = self.temp_root(temp)
            with patch.object(driver, 'ROOT', root), \
                 patch.object(driver.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run, \
                 patch.object(driver, 'stamp'):
                driver.correctness(args)
        argv = run.call_args.args[0]
        self.assertIn('--shared-host-churn', argv)
        self.assertNotIn('--parallel-score-checks', argv)
        self.assertEqual(argv[argv.index('--stage') + 1], 'host')

    def test_host_cli_forwards_parallel_score_checks_only_when_enabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as temp:
                root = self.temp_root(temp)
                argv = ['host_driver.py', 'host', '--shared-host-churn']
                if enabled:
                    argv.append('--parallel-score-checks')
                with patch.object(driver, 'ROOT', root), \
                     patch.object(driver.sys, 'argv', argv), \
                     patch.object(driver.subprocess, 'run',
                                  return_value=SimpleNamespace(returncode=0)) as run, \
                     patch.object(driver, 'stamp'):
                    driver.main()
                forwarded = run.call_args.args[0]
                self.assertEqual('--parallel-score-checks' in forwarded, enabled)
                self.assertIn('--shared-host-churn', forwarded)

    def test_quick_resolves_reuse_receipt_under_root_and_passes_it_to_runner(self):
        args = SimpleNamespace(name='quick_reuse', workers=32, seconds=10,
                               warm_admission_step=4,
                               reuse_host_preloads='results/host/shared_preloads.json')
        with tempfile.TemporaryDirectory() as temp:
            root = self.temp_root(temp)
            (root / 'vendor').mkdir()
            (root / 'vendor/quick_hot_sglang.py').write_text('# fixture\n')
            (root / 'results/host').mkdir(parents=True)
            (root / 'results/host/command.json').write_text('{}')
            (root / 'receipts/server.json').write_text(json.dumps({'name': 'profile'}))
            (root / 'results/profile').mkdir(parents=True)
            (root / 'results/profile/command.json').write_text('{}')
            (root / 'results/host/shared_preloads.json').write_text('{}')
            result = {'result_path': str(root / 'results/quick_reuse/result.json'),
                      'status': 'completed', 'elapsed_s': 10,
                      'metrics': {}, 'errors': [], 'warmup': {'admission': {}}}
            run_quick = Mock(return_value=result)
            module = SimpleNamespace(run_quick=run_quick)
            with patch.object(driver, 'ROOT', root), patch.object(driver, 'URL', 'http://fixture'), \
                 patch.object(driver, 'load', return_value=module), patch.object(driver, 'stamp'):
                driver.quick(args)
            self.assertEqual(run_quick.call_args.kwargs['reuse_host_preloads'],
                             root / 'results/host/shared_preloads.json')


if __name__ == '__main__':
    unittest.main()
