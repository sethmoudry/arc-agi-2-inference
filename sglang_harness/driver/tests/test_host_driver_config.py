import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('host_driver_config_test', ROOT / 'host_driver.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def test_int3_sources_compile_without_input_hash_checks():
    for filename in driver.INT3_SOURCE_FILES:
        source = ROOT / "vendor" / "int3_source" / filename
        compile(source.read_text(), str(source), 'exec')


def test_ssh_command_uses_configured_host_and_port():
    command = driver.ssh_command('gpu.example.test', 2222, 'runner')
    assert command[command.index('-p') + 1] == '2222'
    assert command[-1] == 'runner@gpu.example.test'


@pytest.mark.parametrize('value', [0, -1])
def test_pool_token_cap_rejects_nonpositive_values(value):
    with pytest.raises(ValueError, match='must be positive'):
        driver.validate_pool_token_cap(value)


def test_pool_token_cap_rejects_noninteger_value():
    with pytest.raises(ValueError, match='must be an integer'):
        driver.validate_pool_token_cap('500000')


def test_pool_token_cap_cli_rejects_noninteger_text(monkeypatch):
    monkeypatch.setattr('sys.argv', ['host_driver.py', 'boot', '--pool-token-cap', 'five'])
    with pytest.raises(SystemExit):
        driver.main()


def _boot_fixture(tmp_path, *, extra_options=None, pair_split=False, pool_token_cap=None):
    root = tmp_path / 'sglang_harness' / 'driver'
    root.mkdir(parents=True)
    (root / 'receipts').mkdir()
    (root / 'receipts/runtime_config.json').write_text(json.dumps({
        'python': '/usr/bin/python3', 'env': {},
    }))
    kernel = SimpleNamespace(
        settings=lambda: {},
        server_options=lambda settings, target, draft: {'--model-path': str(target)},
    )
    process = SimpleNamespace(pid=1234, poll=lambda: None)
    args = SimpleNamespace(
        hicache=False, hicache_gb=20, slots=32, mamba_slots=64,
        prefill_chunk=2048, memory_fraction=.973, draft_directory='draft',
        extra_options=extra_options, allocator=None, extra_env=None,
        pair_split=pair_split, p2p=False, name='pool_cap_test',
        pool_token_cap=pool_token_cap,
    )
    with patch.object(driver, 'ROOT', root), \
         patch.object(driver, 'gpu', return_value=[{'used_mib': 0}]), \
         patch.object(driver, 'load', return_value=kernel), \
         patch.object(driver, 'request', side_effect=[{}, {}]), \
         patch.object(driver.subprocess, 'Popen', return_value=process), \
         patch.object(driver, 'stamp'):
        driver.boot(args)
    return root


def test_raw_max_total_tokens_option_stays_rejected_without_explicit_cap(tmp_path):
    root = tmp_path / 'sglang_harness' / 'driver'
    root.mkdir(parents=True)
    (root / 'receipts').mkdir()
    (root / 'receipts/runtime_config.json').write_text(json.dumps({
        'python': '/usr/bin/python3', 'env': {},
    }))
    kernel = SimpleNamespace(
        settings=lambda: {},
        server_options=lambda settings, target, draft: {'--model-path': str(target)},
    )
    args = SimpleNamespace(
        hicache=False, slots=32, mamba_slots=64, prefill_chunk=2048,
        memory_fraction=.973, draft_directory='draft',
        extra_options=json.dumps({'--max-total-tokens': '500000'}),
        allocator=None, extra_env=None, pair_split=False, p2p=False,
        name='raw_cap_test', pool_token_cap=None,
    )
    with patch.object(driver, 'ROOT', root), \
         patch.object(driver, 'gpu', return_value=[{'used_mib': 0}]), \
         patch.object(driver, 'load', return_value=kernel):
        with pytest.raises(RuntimeError, match='Forbidden experimental server option'):
            driver.boot(args)


def test_explicit_aligned_pool_cap_survives_pair_split(tmp_path):
    root = _boot_fixture(
        tmp_path, pair_split=True, pool_token_cap=500000,
    )
    receipt = json.loads((root / 'results/pool_cap_test/command.json').read_text())
    assert receipt['options']['--max-total-tokens'] == '500000'
    assert receipt['options']['--page-size'] == '32'
    assert receipt['options']['--dcp-size'] == '2'


def test_missing_pool_cap_keeps_server_default_unchanged(tmp_path):
    root = _boot_fixture(tmp_path)
    receipt = json.loads((root / 'results/pool_cap_test/command.json').read_text())
    assert '--max-total-tokens' not in receipt['options']


def test_pair_split_pool_cap_must_match_page_alignment():
    with pytest.raises(ValueError, match='divisible by 32'):
        driver.validate_pool_token_cap(500001, pair_split=True)


def test_server_log_append_mode_preserves_startup_lines_from_a_second_writer(tmp_path):
    path = tmp_path / 'server.log'
    path.write_text('stale log contents\n')

    with driver.open_server_log(path) as child_log:
        with path.open('a') as startup_log:
            startup_log.write('SGLANG_FEATURE startup\n')
            startup_log.flush()
        os.write(child_log.fileno(), b'native child later output\n')

    assert path.read_text() == 'SGLANG_FEATURE startup\nnative child later output\n'


def _ninja_bootstrap_spy():
    calls = []

    def bootstrap(*args):
        calls.append(args)
        return 'runtime', {'PATH': '/verified'}, {'status': 'verified'}

    return SimpleNamespace(bootstrap_ninja=bootstrap), calls


def test_resume_ninja_bootstrap_restores_verified_legacy_prerequisite(tmp_path):
    root = tmp_path / 'driver'
    tool = root / 'tools/ninja'
    receipt = root / 'receipts/ninja_prerequisite.json'
    tool.parent.mkdir(parents=True)
    receipt.parent.mkdir(parents=True)
    payload = b'pinned ninja binary'
    tool.write_bytes(payload)
    receipt.write_text(json.dumps({'binary_sha256': driver.hashlib.sha256(payload).hexdigest()}))
    site = tmp_path / 'site'
    base, calls = _ninja_bootstrap_spy()
    runtime, manifest, env = object(), {}, {'PATH': '/old'}

    result = driver._resume_bootstrap_ninja(base, root, runtime, manifest, site, env)

    restored = site / 'ninja/data/bin/ninja'
    assert restored.read_bytes() == payload
    assert restored.stat().st_mode & 0o111
    assert result == ('runtime', {'PATH': '/verified'}, {'status': 'verified'})
    assert calls == [(runtime, manifest, site, env)]


def test_resume_ninja_bootstrap_uses_canonical_path_without_legacy_files(tmp_path):
    root = tmp_path / 'driver'
    root.mkdir()
    site = tmp_path / 'site'
    base, calls = _ninja_bootstrap_spy()
    runtime, manifest, env = object(), {}, {'PATH': '/old'}

    driver._resume_bootstrap_ninja(base, root, runtime, manifest, site, env)

    assert not (site / 'ninja/data/bin/ninja').exists()
    assert calls == [(runtime, manifest, site, env)]


def test_resume_ninja_bootstrap_rejects_one_missing_legacy_file(tmp_path):
    for missing in ('tool', 'receipt'):
        root = tmp_path / missing
        tool = root / 'tools/ninja'
        receipt = root / 'receipts/ninja_prerequisite.json'
        tool.parent.mkdir(parents=True)
        receipt.parent.mkdir(parents=True)
        if missing == 'tool':
            receipt.write_text('{}')
        else:
            tool.write_bytes(b'ninja')
        base, calls = _ninja_bootstrap_spy()

        try:
            driver._resume_bootstrap_ninja(base, root, object(), {}, tmp_path / 'site', {})
        except RuntimeError as exc:
            assert 'both exist' in str(exc)
        else:
            raise AssertionError(f'missing legacy {missing} must fail')
        assert not calls


def test_resume_ninja_bootstrap_rejects_a_bad_legacy_hash(tmp_path):
    root = tmp_path / 'driver'
    tool = root / 'tools/ninja'
    receipt = root / 'receipts/ninja_prerequisite.json'
    tool.parent.mkdir(parents=True)
    receipt.parent.mkdir(parents=True)
    tool.write_bytes(b'ninja payload')
    receipt.write_text(json.dumps({'binary_sha256': '0' * 64}))
    base, calls = _ninja_bootstrap_spy()

    try:
        driver._resume_bootstrap_ninja(base, root, object(), {}, tmp_path / 'site', {})
    except RuntimeError as exc:
        assert 'differs' in str(exc)
    else:
        raise AssertionError('bad legacy Ninja hash must fail')
    assert not calls


def test_boot_command_receipt_records_mamba_and_pre_kv_switches():
    with __import__('tempfile').TemporaryDirectory() as temp:
        root = Path(temp) / 'sglang_harness' / 'driver'
        root.mkdir(parents=True)
        receipts = root / 'receipts'
        receipts.mkdir()
        (receipts / 'runtime_config.json').write_text(json.dumps({
            'python': '/usr/bin/python3',
            'env': {
                'SGLANG_MAMBA_COMPACT_STATE': '1',
                'SGLANG_PRE_KV_PROFILE': '1',
                'SGLANG_PRE_KV_MEASURED_PEAK': '1',
                'SGLANG_QWEN4_PLE_INPLACE_SILU': '1',
                'SGLANG_MARLIN_MOE_CHUNK_TOKENS': '512',
            },
        }))
        kernel = SimpleNamespace(
            settings=lambda: {},
            server_options=lambda settings, target, draft: {'--model-path': str(target)},
        )
        reporter = SimpleNamespace(startup_lines=lambda *args, **kwargs: [])
        process = SimpleNamespace(pid=1234, poll=lambda: None)
        args = SimpleNamespace(
            hicache=False, slots=32, mamba_slots=128, prefill_chunk=2048,
            memory_fraction=.94, draft_directory='draft', extra_options=None,
            allocator=None, extra_env=None, pair_split=False, p2p=False,
            name='receipt_test', image_memory_profile=True, warm_admission_step=None,
        )
        with patch.object(driver, 'ROOT', root), \
             patch.object(driver, 'gpu', return_value=[{'used_mib': 0, 'free_mib': 1000}]), \
             patch.object(driver, 'load', side_effect=lambda name, _path: reporter if name == 'sglang_feature_monitor' else kernel), \
             patch.object(driver, 'request', side_effect=[{}, {}]), \
             patch.object(driver.subprocess, 'Popen', return_value=process), \
             patch.object(driver, 'stamp'):
            driver.boot(args)

        receipt = json.loads((root / 'results/receipt_test/command.json').read_text())
        assert receipt['environment']['SGLANG_MAMBA_COMPACT_STATE'] == '1'
        assert receipt['environment']['SGLANG_PRE_KV_PROFILE'] == '1'
        assert receipt['environment']['SGLANG_PRE_KV_MEASURED_PEAK'] == '1'
        assert receipt['environment']['SGLANG_QWEN4_PLE_INPLACE_SILU'] == '1'
        assert receipt['environment']['SGLANG_MARLIN_MOE_CHUNK_TOKENS'] == '512'
        assert receipt['environment']['SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE'] == '1'
        assert receipt['environment']['SGLANG_MM_ENCODER_MAX_ITEMS'] == '2'
        assert receipt['argv'][:2] == ['/usr/bin/python3', str(root / 'source/server_entry.py')]


def test_boot_hicache_auto_budget_records_estimate_and_forces_pool_mode(tmp_path):
    root = tmp_path / 'sglang_harness' / 'driver'
    root.mkdir(parents=True)
    receipts = root / 'receipts'
    receipts.mkdir()
    (receipts / 'runtime_config.json').write_text(json.dumps({
        'python': '/usr/bin/python3', 'env': {'PYTORCH_CUDA_ALLOC_CONF': 'pinned_max_round_threshold_mb:256'},
    }))
    kernel = SimpleNamespace(
        settings=lambda: {},
        server_options=lambda settings, target, draft: {
            '--model-path': str(target), '--enable-hierarchical-cache': None,
            '--hicache-ratio': '0.25',
        },
    )
    host_budget = SimpleNamespace(
        _ple_size=lambda target: (8_000_000_000, 4),
        estimate_ple_pinned_bytes=lambda raw, ranks, allocator: 8_589_934_592,
    )
    process = SimpleNamespace(pid=1234, poll=lambda: None)
    args = SimpleNamespace(
        hicache=False, hicache_auto_budget=True, hicache_gb=20, slots=32, mamba_slots=64,
        prefill_chunk=2048, memory_fraction=.973, draft_directory='draft', extra_options=None,
        allocator=None, extra_env=None, pair_split=False, p2p=False, name='auto_budget_test',
    )
    with patch.object(driver, 'ROOT', root), \
         patch.object(driver, 'gpu', return_value=[{'used_mib': 0, 'free_mib': 1000}]), \
         patch.object(driver, 'load', side_effect=lambda name, _path: host_budget if name == 'sglang_host_budget' else kernel), \
         patch.object(driver, 'request', side_effect=[{}, {}]), \
         patch.object(driver.subprocess, 'Popen', return_value=process) as popen, \
         patch.object(driver, 'stamp'):
        driver.boot(args)

    command = json.loads((root / 'results/auto_budget_test/command.json').read_text())
    assert command['hicache'] is True
    assert command['hicache_auto_budget']['ple_source_bytes'] == 8_000_000_000
    assert command['hicache_auto_budget']['estimated_pinned_ple_bytes'] == 8_589_934_592
    assert command['options']['--hicache-size'] == '1'
    assert '--hicache-ratio' not in command['options']
    assert command['environment']['SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE'] is None
    assert command['environment']['SGLANG_MM_ENCODER_MAX_ITEMS'] is None
    env = popen.call_args.kwargs['env']
    assert env['SGLANG_HICACHE_AUTO_BUDGET'] == '1'
    assert env['SGLANG_HICACHE_PLE_ESTIMATE_BYTES'] == '8589934592'
    assert env['SGLANG_HICACHE_BUDGET_RECEIPT'].endswith('/hicache_memory_budget.json')


def _run_mocked_prod_apply(tmp_path, action):
    root = tmp_path / 'sglang_harness' / 'driver'
    root.mkdir(parents=True)
    receipts = root / 'receipts'
    receipts.mkdir()
    site = root / 'site'
    site.mkdir()
    (receipts / 'runtime_config.json').write_text(json.dumps({'site': str(site)}))
    source_dir = root / 'vendor' / 'int3_source'
    source_dir.mkdir(parents=True)
    for filename in driver.INT3_SOURCE_FILES:
        shutil.copy2(ROOT / 'vendor' / 'int3_source' / filename, source_dir / filename)
    args = SimpleNamespace(action=action)

    def run_command(command, **kwargs):
        if action == 'prekv-profile-apply' and command[1].endswith('apply_profiled_pre_kv_hooks.py'):
            profile_receipt = receipts / 'profiled_pre_kv' / 'receipt.json'
            profile_receipt.parent.mkdir(parents=True, exist_ok=True)
            profile_receipt.write_text(json.dumps({
                'native_int3_patch': {
                    'path': 'sglang_int3/native_int3/native_int3.py',
                    'before_sha256': '47b21543ca9d0748061a575bf2ec7a9407295050cbc2c5ae4012348ff316ec69',
                    'after_sha256': '319077fc48ed3dbb19bfda911439fe855772723635ebe1a1e1bd1283e2263bad',
                },
            }))

    with patch.object(driver, 'ROOT', root), \
         patch.object(driver, 'gpu', return_value=[{'used_mib': 0}]), \
         patch.object(driver.subprocess, 'run', side_effect=run_command) as run, \
         patch.object(driver, 'stamp') as stamp:
        driver.prod_apply(args)
    return root, run, stamp


def test_prod_apply_keeps_the_simple_model_runner_hook_command(tmp_path):
    root, run, stamp = _run_mocked_prod_apply(tmp_path, 'prod-apply')

    assert run.call_count == 2
    command = run.call_args_list[1].args[0]
    assert command == [driver.sys.executable,
        str(root / 'vendor' / 'apply_pre_kv_model_runner_hooks.py'),
        str(root / 'site' / 'sglang/srt/model_executor/model_runner.py'),
        '--receipt-dir', str(root / 'receipts/pre_kv_patch_live')]
    assert stamp.call_args.kwargs['pre_kv_hook'] == 'apply_pre_kv_model_runner_hooks.py'


def test_profile_apply_uses_the_complete_profiled_hook_command(tmp_path):
    root, run, stamp = _run_mocked_prod_apply(tmp_path, 'prekv-profile-apply')

    assert run.call_count == 3
    command = run.call_args_list[1].args[0]
    assert command == [driver.sys.executable,
        str(root / 'vendor' / 'apply_profiled_pre_kv_hooks.py')]
    assert run.call_args_list[2].args[0] == [
        driver.sys.executable, str(root / 'vendor' / 'apply_hicache_auto_budget.py')]
    assert stamp.call_args.kwargs['pre_kv_hook'] == 'apply_profiled_pre_kv_hooks.py'
    files = json.loads((root / 'receipts' / 'production_int3_files.json').read_text())
    native = next(row for row in files if row['path'] == 'sglang_int3/native_int3/native_int3.py')
    assert native['before_sha256'] == '47b21543ca9d0748061a575bf2ec7a9407295050cbc2c5ae4012348ff316ec69'
    assert native['after_sha256'] == '319077fc48ed3dbb19bfda911439fe855772723635ebe1a1e1bd1283e2263bad'


def test_pre_kv_profile_dispatch_routes_to_production_apply(tmp_path):
    with patch.object(driver, 'ROOT', tmp_path), \
         patch.object(driver.sys, 'argv', ['host_driver.py', 'prekv-profile-apply']), \
         patch.object(driver, 'prod_apply') as apply:
        driver.main()

    assert apply.call_count == 1
    assert apply.call_args.args[0].action == 'prekv-profile-apply'


def test_profile_apply_keeps_the_stopped_gpu_guard():
    args = SimpleNamespace(action='prekv-profile-apply')
    with patch.object(driver, 'gpu', return_value=[{'used_mib': 101}]), \
         patch.object(driver.subprocess, 'run') as run:
        try:
            driver.prod_apply(args)
        except RuntimeError as exc:
            assert 'stopped server' in str(exc)
        else:
            raise AssertionError('profile apply must reject an active GPU')
    run.assert_not_called()


def test_pair_phase2_uses_canonical_sibling_installer():
    with __import__('tempfile').TemporaryDirectory() as temp:
        root = Path(temp) / 'sglang_harness' / 'driver'
        root.mkdir(parents=True)
        installer = root.parent / 'pair_split' / 'install.py'
        installer.parent.mkdir()
        installer.write_text('# installer placeholder\n')
        receipts = root / 'receipts'
        receipts.mkdir()
        (receipts / 'runtime_config.json').write_text(json.dumps({'site': str(root / 'site')}))
        args = SimpleNamespace(action='pair-phase2')
        with patch.object(driver, 'ROOT', root), patch.object(driver, 'gpu', return_value=[{'used_mib': 0}]), \
             patch.object(driver.subprocess, 'run') as run, patch.object(driver, 'stamp'):
            driver.pair_install(args)
        assert run.call_count == 2
        first = run.call_args_list[0].args[0]
        assert Path(first[1]) == installer
        assert first[2] == 'apply'
        assert Path(first[first.index('--runtime-root') + 1]) == root / 'site'
        assert run.call_args_list[1].args[0][2] == 'verify'


def test_pair_rollback_uses_canonical_sibling_installer():
    with __import__('tempfile').TemporaryDirectory() as temp:
        root = Path(temp) / 'sglang_harness' / 'driver'
        root.mkdir(parents=True)
        installer = root.parent / 'pair_split' / 'install.py'
        installer.parent.mkdir()
        installer.write_text('# installer placeholder\n')
        receipts = root / 'receipts'
        receipts.mkdir()
        (receipts / 'runtime_config.json').write_text(json.dumps({'site': str(root / 'site')}))
        args = SimpleNamespace(action='pair-rollback')
        with patch.object(driver, 'ROOT', root), patch.object(driver, 'gpu', return_value=[{'used_mib': 0}]), \
             patch.object(driver.subprocess, 'run') as run, patch.object(driver, 'stamp'):
            driver.pair_install(args)
        assert run.call_count == 1
        command = run.call_args.args[0]
        assert Path(command[1]) == installer
        assert command[2] == 'rollback'


def test_sync_results_uses_driver_root_for_remote_snapshot_and_rsync():
    with __import__('tempfile').TemporaryDirectory() as temp:
        local_root = Path(temp) / 'driver'
        local_root.mkdir()
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            if command[0] == 'rsync':
                destination = Path(command[-1])
                destination.mkdir(parents=True, exist_ok=True)
                (destination / 'hash_manifest.json').write_text('{}')
            return SimpleNamespace(returncode=0)

        with patch.object(driver, 'ROOT', local_root), \
             patch.object(driver, 'REMOTE_ROOT', '/srv/sglang_harness'), \
             patch.object(driver, 'SSH', ['ssh', '-p', '2222', 'runner@gpu.example.test']), \
             patch.object(driver, 'SSH_USER', 'runner'), \
             patch.object(driver, 'SSH_HOST', 'gpu.example.test'), \
             patch.object(driver.subprocess, 'run', side_effect=fake_run), \
             patch.object(driver.time, 'time_ns', return_value=123):
            result = driver.sync_results()

        assert result['all_sha256_match'] is True
        assert len(calls) == 2
        snapshot_code = __import__('shlex').split(calls[0][-1])[-1]
        assert "r=pathlib.Path('/srv/sglang_harness/driver')" in snapshot_code
        assert "s=r/'exports'/'snapshot_123'" in snapshot_code
        assert "for d in ['results','logs','receipts']" in snapshot_code
        assert calls[1][0] == 'rsync'
        assert calls[1][-2] == 'runner@gpu.example.test:/srv/sglang_harness/driver/exports/snapshot_123/'
