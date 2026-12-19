#!/usr/bin/env python3
"""sglang: one SGLang server, exact v5 installation, and measured replay arms."""
import argparse
import ast
import base64
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
import textwrap
import types
import urllib.request
import zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
SSH_HOST = os.environ.get('SGLANG_HOST', 'localhost')
SSH_PORT = int(os.environ.get('SGLANG_SSH_PORT', '22'))
SSH_USER = os.environ.get('SGLANG_USER', 'root')
INSTANCE_ID = os.environ.get('SGLANG_INSTANCE_ID')
VAST_CLI = os.environ.get('SGLANG_VAST_CLI', 'vastai')
REMOTE_ROOT = os.environ.get('SGLANG_ROOT', '/workspace/sglang_harness')
SERVER_HOST = os.environ.get('SGLANG_SERVER_HOST', '127.0.0.1')
SERVER_PORT = int(os.environ.get('SGLANG_SERVER_PORT', '8003'))
URL = f'http://{SERVER_HOST}:{SERVER_PORT}'
INT3_SOURCE_FILES = ('moe.py', 'int3_kernels.py', 'workspace.py')
for _cache_name, _cache_dir in {'MPLCONFIGDIR':'matplotlib','CUDA_CACHE_PATH':'cuda',
                               'XDG_CACHE_HOME':'base','NUMBA_CACHE_DIR':'numba'}.items():
    os.environ[_cache_name] = str(ROOT/'cache'/_cache_dir)
def ssh_command(host=SSH_HOST, port=SSH_PORT, user=SSH_USER):
    return ['ssh', '-i', str(Path.home()/'.ssh/id_rsa'), '-p', str(port),
            '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', f'{user}@{host}']


SSH = ssh_command()


def write(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(row, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def open_server_log(path):
    """Truncate the log once, then use append mode for every writer."""
    path = Path(path)
    path.write_text("")
    return path.open("a")


def stamp(stage, **row):
    row['time_et'] = datetime.now(ZoneInfo('America/New_York')).isoformat()
    print('SGLANG_' + stage.upper() + ' ' + json.dumps(row, sort_keys=True), flush=True)
    write(ROOT/'results'/f'{stage.lower()}.json', row)
    with (ROOT/'results/events.jsonl').open('a') as f:
        f.write(json.dumps(dict(stage=stage, **row)) + '\n')
    return row


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def validate_pool_token_cap(value, pair_split=False):
    """Validate an explicit physical KV row cap before adding its CLI option."""
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError('--pool-token-cap must be an integer')
    if value <= 0:
        raise ValueError('--pool-token-cap must be positive')
    if pair_split and value % 32:
        raise ValueError('--pool-token-cap must be divisible by 32 with pair-split')
    return value


def request(path, data=None, timeout=30):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(URL + path, data=body,
        headers={'Content-Type':'application/json'} if body else {})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        raw = f.read()
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode()


def fetch():
    # The signed download URL stays in memory. Do not log it.
    url = sys.stdin.read().strip()
    dest = ROOT/'inputs/runtime/runtime.tgz'
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = dict(archive_sha256='5905f6342b6480c83c3efae75d3788582ad819c81706ecdfecfbad7b66c08f3c',
                    archive_bytes=15092426638)
    if (dest.parent/'runtime-manifest.json').exists():
        expected = json.loads((dest.parent/'runtime-manifest.json').read_text())
    start = time.monotonic()
    # Use parallel HTTP ranges. Pass the signed URL on stdin, never in argv or logs.
    if dest.with_suffix('.partial').exists() and not dest.exists():
        dest.with_suffix('.partial').replace(dest)
    subprocess.run(['aria2c','--input-file=-','--quiet=true','--continue=true',
        '--allow-overwrite=true','--auto-file-renaming=false','--max-connection-per-server=16',
        '--split=16','--min-split-size=16M','--max-tries=5','--retry-wait=3',
        '--dir='+str(dest.parent),'--out='+dest.name], input=url+'\n', text=True,
        check=True, timeout=2400)
    sha = digest(dest)
    size = dest.stat().st_size
    if sha != expected['archive_sha256'] or size != expected['archive_bytes']:
        raise RuntimeError('Runtime archive integrity failed')
    stamp('download', bytes=size, sha256=sha, elapsed_s=time.monotonic()-start)


def configure_assets_dataset(kernel, manifest_path):
    """Resolve the published dataset name from its pinned local manifest."""
    path = Path(manifest_path)
    if digest(path) != kernel.ASSET_MANIFEST_SHA256:
        raise RuntimeError('The assets manifest SHA-256 differs')
    dataset = json.loads(path.read_text())['dataset']
    if kernel.ASSETS_DATASET and kernel.ASSETS_DATASET != dataset:
        raise RuntimeError('The configured assets dataset differs from the pinned manifest')
    kernel.ASSETS_DATASET = dataset
    return dataset


def install():
    if (ROOT/'installed/runtime').exists() and not (ROOT/'results/install.json').exists():
        # The sealed Ninja wheel uses the current wheel script layout. Expose
        # that exact binary to the canonical installer's system-tool fallback.
        manifest = json.loads((ROOT/'inputs/runtime/runtime-manifest.json').read_text())
        runtime = ROOT/'installed/runtime'
        wheel = next((runtime/'wheelhouse').glob('ninja-*.whl'))
        pin = manifest['files'][wheel.relative_to(runtime).as_posix()]
        if wheel.stat().st_size != pin['bytes'] or digest(wheel) != pin['sha256']:
            raise RuntimeError('Sealed Ninja wheel differs')
        with zipfile.ZipFile(wheel) as z:
            binaries = [n for n in z.namelist() if n.endswith('.data/scripts/ninja')]
            records = [n for n in z.namelist() if n.endswith('.dist-info/RECORD')]
            if len(binaries) != 1 or len(records) != 1:
                raise RuntimeError('Unexpected Ninja wheel layout')
            payload = z.read(binaries[0])
            sha = hashlib.sha256(payload).hexdigest()
            encoded = base64.urlsafe_b64encode(bytes.fromhex(sha)).decode().rstrip('=')
            row = [r for r in csv.reader(z.read(records[0]).decode().splitlines()) if r[0] == binaries[0]]
            if row != [[binaries[0], 'sha256='+encoded, str(len(payload))]]:
                raise RuntimeError('Ninja binary differs from wheel RECORD')
        tools = ROOT/'tools'
        tools.mkdir(exist_ok=True)
        (tools/'ninja').write_bytes(payload)
        (tools/'ninja').chmod(0o755)
        write(ROOT/'receipts/ninja_prerequisite.json', dict(wheel_sha256=pin['sha256'],
            binary_sha256=sha, member=binaries[0], method='Canonical system-tool fallback; exact sealed wheel bytes.'))
        failed = ROOT/('installed_failed_'+str(int(time.time())))
        (ROOT/'installed').rename(failed)
    if (ROOT/'tools/ninja').exists():
        os.environ['PATH'] = str(ROOT/'tools')+os.pathsep+os.environ.get('PATH','')
    # The sealed toolkit keeps static CUDA libraries in cuda/lib. GCC uses
    # LIBRARY_PATH for NVCC's host link step; preserve this in the server env.
    os.environ['LIBRARY_PATH'] = str(ROOT/'installed/runtime/cuda/lib')+os.pathsep+os.environ.get('LIBRARY_PATH','')
    kernel = load('sglang_runtime', ROOT.parent/'runtime/run_kernel.py')
    kernel.SOURCE_ROOT = str(ROOT/'source')
    configure_assets_dataset(kernel, ROOT/'inputs/assets_v2/asset-manifest.json')
    mounts = ROOT/'inputs/mounts'
    for name, target in [((kernel.ASSETS_DATASET.split('/')[-1] if kernel.ASSETS_DATASET else 'assets'),'assets_v2'),
                         (os.environ.get('SGLANG_RUNTIME_DATASET', 'arc2-sglang-l4-runtime'),'runtime'),
                         ('sglang-int3-overlay','overlay_v3')]:
        link = mounts/name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(ROOT/'inputs'/target, target_is_directory=True)
    # Host serving must validate the sealed labels but never stage them locally.
    source = kernel.load_assets(str(mounts), serving_only=True)
    # Keep all files under the user-authorized directory. This changes only
    # the installer's location guard. All installation code and payloads stay exact.
    original = (source/'runtime.py').read_text()
    before = "root.resolve().is_relative_to(Path('/tmp').resolve())"
    after = 'root.resolve().is_relative_to(TMP_ROOT.resolve())'
    if original.count(before) != 1:
        raise RuntimeError('Installer relocation anchor differs')
    relocated = original.replace(before, after)
    base = types.ModuleType('sglang_exact_runtime')
    base.__file__ = str(source/'runtime.py')
    sys.modules[base.__name__] = base
    exec(compile(relocated, base.__file__, 'exec'), base.__dict__)
    write(ROOT/'receipts/installer_relocation.json', dict(
        original_sha256=hashlib.sha256(original.encode()).hexdigest(),
        executed_sha256=hashlib.sha256(relocated.encode()).hexdigest(),
        before=before, after=after, reason='Keep all writes under the configured runtime root.'))
    base.TMP_ROOT = ROOT/'installed'
    base.WORKING_DIR = ROOT/'results/install'
    base.TMP_ROOT.mkdir(parents=True, exist_ok=True)
    base.WORKING_DIR.mkdir(parents=True, exist_ok=True)
    base.C.update(input_root=str(mounts), source_root=str(source),
        server_env=kernel.runtime_env_from_settings(kernel.settings()),
        gpu_profile=json.loads((source/'gpu-profile.json').read_text()))
    start = time.monotonic()
    runtime, site = base.install_runtime(source, kernel.settings())
    finish_runtime(base, kernel, source, runtime, site, start)


def finish_runtime(base, kernel, source, runtime, site, start):
    # Save selected, non-secret runtime variables. Never save inherited credentials.
    explicit = {'PATH','LD_LIBRARY_PATH','LIBRARY_PATH','CUDA_HOME','PYTHONPATH','TZ',
                'PYTHONDONTWRITEBYTECODE','PYTORCH_CUDA_ALLOC_CONF','TOKENIZERS_PARALLELISM',
                'TRANSFORMERS_NO_TF','TRANSFORMERS_NO_TORCHVISION','USE_TF','CUDA_VISIBLE_DEVICES',
                'NVCC_APPEND_FLAGS','TORCH_CUDA_ARCH_LIST','TORCH_EXTENSIONS_DIR','TRITON_CACHE_DIR',
                'FLASHINFER_WORKSPACE_BASE','HF_HOME','HF_HUB_OFFLINE','HF_DATASETS_OFFLINE',
                'TRANSFORMERS_OFFLINE','SGLANG_RUNTIME_ROOT','PYTHONUSERBASE',
                'MPLCONFIGDIR','CUDA_CACHE_PATH','XDG_CACHE_HOME','NUMBA_CACHE_DIR'}
    env = {k:v for k,v in base.C['runtime_env'].items()
           if k in explicit or k.startswith(('SGLANG_','NCCL_'))}
    env.update(TMPDIR=str(ROOT/'tmp'), TMP=str(ROOT/'tmp'), TEMP=str(ROOT/'tmp'))
    (ROOT/'tmp').mkdir(exist_ok=True)
    env.pop('SGLANG_REQ_WAITING_TIMEOUT', None)
    env.pop('SGLANG_REQ_RUNNING_TIMEOUT', None)
    cfg = dict(runtime=str(runtime), site=str(site), source=str(source), env=env,
        python=sys.executable, kernel_runtime_manifest=kernel.RUNTIME_MANIFEST_SHA256)
    write(ROOT/'receipts/runtime_config.json', cfg)
    write(ROOT/'results/install/summary.json', base.SUMMARY)
    stage = [sys.executable,'-m','sglang_int3.staging','--model',str(ROOT/'inputs/model_b'),
        '--view',str(ROOT/'target'),'--draft',str(ROOT/'inputs/mtp'),
        '--draft-view',str(ROOT/'draft')]
    with (ROOT/'logs/staging.log').open('w') as log:
        subprocess.run(stage, env=dict(os.environ, **env), cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=300)
    stamp('install', elapsed_s=time.monotonic()-start,
        runtime_manifest=kernel.RUNTIME_MANIFEST_SHA256,
        patch_manifest=base.SUMMARY['runtime_patches']['manifest_sha256'],
        qsa_preflight=dict(ok=base.SUMMARY['qsa_preflight']['ok'],
            checks=len(base.SUMMARY['qsa_preflight']['checks'])))


def _resume_bootstrap_ninja(base, root, runtime, manifest, site, env):
    """Restore a sealed legacy Ninja tool when present, then use canonical setup."""
    root = Path(root)
    tool = root/'tools/ninja'
    receipt = root/'receipts/ninja_prerequisite.json'
    tool_exists, receipt_exists = tool.is_file(), receipt.is_file()
    if tool_exists != receipt_exists:
        raise RuntimeError(
            'Legacy Ninja prerequisite is incomplete; tools/ninja and '
            'receipts/ninja_prerequisite.json must both exist'
        )
    if tool_exists:
        payload = tool.read_bytes()
        pin = json.loads(receipt.read_text())
        if hashlib.sha256(payload).hexdigest() != pin.get('binary_sha256'):
            raise RuntimeError('Ninja prerequisite differs')
        binary = Path(site)/'ninja/data/bin/ninja'
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_bytes(payload)
        binary.chmod(0o755)
    return base.bootstrap_ninja(runtime, manifest, site, env)


def resume_install():
    """Continue the canonical installer after its host-only Matplotlib import."""
    start = time.monotonic()
    source = ROOT/'source'
    kernel = load('sglang_runtime', ROOT.parent/'runtime/run_kernel.py')
    base = load('sglang_runtime', source/'runtime.py')
    base.TMP_ROOT = ROOT/'installed'
    base.WORKING_DIR = ROOT/'results/install'
    base.C.update(input_root=str(ROOT/'inputs/mounts'),
        server_env=kernel.runtime_env_from_settings(kernel.settings()))
    runtime = base.TMP_ROOT/'runtime'
    m = base.checked_manifest(ROOT/'inputs/runtime','runtime-manifest.json',kernel.RUNTIME_MANIFEST_SHA256)
    site = runtime/m['site_packages']
    cuda = runtime/m['cuda_home']
    os.environ['PYTHONUSERBASE'] = str(ROOT/'base_python')
    os.environ['PATH'] = str(ROOT/'tools')+os.pathsep+os.environ.get('PATH','')
    os.environ['LIBRARY_PATH'] = str(cuda/'lib')+os.pathsep+os.environ.get('LIBRARY_PATH','')
    # Restore the canonical environment block verbatim from the sealed installer.
    original = (source/'runtime.py').read_text()
    function = next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='install_runtime')
    nodes = function.body
    begin = next(i for i,n in enumerate(nodes) if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='env_spec')
    end = next(i for i,n in enumerate(nodes) if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Subscript)
        and ast.unparse(n.targets[0]) == "env['SGLANG_RUNTIME_ROOT']")
    block = '\n'.join(ast.get_source_segment(original,n) for n in nodes[begin:end+1])
    code = ('def sglang_restore_env(source,settings,root,site,m,cuda,python_paths,policy):\n'+
        textwrap.indent(block,'    ')+'\n    return env\n')
    exec(compile(code,str(source/'runtime.py')+':environment-checkpoint','exec'),base.__dict__)
    assets = load('sglang_runtime',source/'qsa_assets.py')
    paths = assets.runtime_python_paths(site,source,m)
    env = base.sglang_restore_env(source,kernel.settings(),runtime,site,m,cuda,paths,base.loader_policy_module())
    # Every serving edit must still match the exact canonical receipt.
    patcher = load('sglang_runtime',source/'runtime_patchset.py')
    lines = (ROOT/'logs/install.log').read_text().splitlines()
    rows = [json.loads(line[len('RUNTIME_PATCH_APPLIED '):])
            for line in lines if line.startswith('RUNTIME_PATCH_APPLIED ')]
    inherited = [json.loads(line[len('RUNTIME_PATCH_INHERITED '):])
            for line in lines if line.startswith('RUNTIME_PATCH_INHERITED ')]
    receipt = dict(schema=patcher.SCHEMA,
        manifest_sha256=digest(source/'runtime_patches/manifest.json'),
        files=rows,patch_count=sum(row['patch_count'] for row in rows))
    if inherited:
        receipt['inherited_baseline'] = inherited
    base.SUMMARY['runtime_patches'] = patcher.verify(site,source/'runtime_patches/manifest.json',receipt)
    if base.SUMMARY['runtime_patches']['manifest_sha256'] != (source/'PATCHSET_SHA256').read_text().strip():
        raise RuntimeError('Runtime patch manifest differs at resume')
    base.SUMMARY['runtime_abi'] = base.scan_runtime_abi(runtime,env)
    _, env, base.SUMMARY['ninja'] = _resume_bootstrap_ninja(
        base, ROOT, runtime, m, site, env)
    base.SUMMARY['toolchain_link_probe'] = base.toolchain_link_probe(cuda,env)
    qsa = load('sglang_runtime',source/'qsa_preflight.py')
    base.SUMMARY['qsa_preflight'] = qsa.run(env,timeout=60)
    write(ROOT/'results/install/qsa_preflight.json',base.SUMMARY['qsa_preflight'])
    base.C['runtime_env'] = env
    write(ROOT/'receipts/install_resume.json',dict(
        source_sha256=digest(source/'runtime.py'),
        canonical_environment_block_sha256=hashlib.sha256(block.encode()).hexdigest(),
        resume_after='All 11 source patches, ABI and CUDA link checks passed. Only the host Matplotlib import was missing.',
        base_python=str(ROOT/'base_python'),serving_source_changed=False))
    finish_runtime(base,kernel,source,runtime,site,start)


def gpu():
    r = subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used,memory.free',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=20)
    rows = []
    for line in r.stdout.splitlines():
        a = [v.strip() for v in line.split(',')]
        rows.append(dict(index=int(a[0]), name=a[1], used_mib=int(a[2]), free_mib=int(a[3])))
    if len(rows) != 4 or any(x['name'] != 'NVIDIA L4' for x in rows):
        raise RuntimeError('Expected exactly four L4 GPUs')
    return rows


def stop():
    monitor_receipt = ROOT/'receipts/feature_monitor.json'
    if monitor_receipt.exists():
        monitor = json.loads(monitor_receipt.read_text())
        monitor_pid = int(monitor['pid'])
        try:
            monitor_cmd = Path(f'/proc/{monitor_pid}/cmdline').read_bytes().decode(errors='replace')
        except FileNotFoundError:
            monitor_cmd = ''
        if monitor_cmd and str(ROOT/'vendor/feature_monitor.py') in monitor_cmd:
            try:
                os.kill(monitor_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        monitor_receipt.unlink(missing_ok=True)
    # Stop only the server process group recorded by this experiment.
    pidfile = ROOT/'receipts/server.json'
    if not pidfile.exists():
        return
    row = json.loads(pidfile.read_text())
    pid = row['pid']
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace')
    except FileNotFoundError:
        return
    if str(ROOT/'source/server_entry.py') not in cmd:
        raise RuntimeError('Recorded PID no longer belongs to this experiment')
    os.killpg(pid, signal.SIGTERM)
    for _ in range(30):
        if not Path(f'/proc/{pid}').exists() or all(x['used_mib'] < 100 for x in gpu()):
            break
        time.sleep(1)
    else:
        os.killpg(pid, signal.SIGKILL)
    stamp('server_stopped', pid=pid)


def boot(args):
    pool_token_cap = validate_pool_token_cap(
        getattr(args, 'pool_token_cap', None),
        pair_split=getattr(args, 'pair_split', False),
    )
    cfg = json.loads((ROOT/'receipts/runtime_config.json').read_text())
    inventory = gpu()
    if any(x['used_mib'] > 100 for x in inventory):
        raise RuntimeError('GPUs are not released; no second server will start')
    kernel = load('sglang_runtime', ROOT.parent/'runtime/run_kernel.py')
    auto_hicache_budget = getattr(args, 'hicache_auto_budget', False)
    use_hicache = args.hicache or auto_hicache_budget
    kernel.HIERARCHICAL_CACHE = use_hicache
    kernel.SERVER_SEQUENCE_SLOTS = args.slots
    kernel.MAMBA_CACHE_SLOTS = args.mamba_slots
    kernel.SERVER_BATCH_TOKENS = args.prefill_chunk
    kernel.CAPTURE_SIZES = [x for x in [1,2,4,8,12,16,20,24,28,32] if x <= args.slots]
    kernel.SERVER_MEMORY_FRACTION = args.memory_fraction
    draft_path = Path(args.draft_directory)
    if not draft_path.is_absolute():
        draft_path = ROOT/draft_path
    if not draft_path.is_relative_to(ROOT):
        raise ValueError('Draft directory must be inside sglang')
    folder = ROOT/'results'/args.name
    folder.mkdir(parents=True, exist_ok=True)
    image_memory_profile = getattr(args, 'image_memory_profile', False)
    feature_report = getattr(args, 'feature_report', False) or image_memory_profile
    options = kernel.server_options(kernel.settings(), ROOT/'target', draft_path)
    options.pop('--max-total-tokens', None)
    if use_hicache:
        options['--hicache-size'] = str(args.hicache_gb)
    auto_budget_receipt = None
    if auto_hicache_budget:
        budget = load('sglang_host_budget', ROOT.parent/'runtime/vendor/host_budget.py')
        ple_bytes, ple_file_count = budget._ple_size(ROOT/'target')
        if ple_file_count <= 0 or ple_bytes <= 0:
            raise RuntimeError('HiCache auto budget requires nonempty PLE checkpoint shards')
    if args.extra_options:
        options.update(json.loads(args.extra_options))
    if feature_report:
        options['--enable-metrics'] = None
    if image_memory_profile:
        # Match the active vLLM image cap and per-request modality limits.
        # The preprocess cache is a CPU LRU capacity, not a per-worker GPU allocation.
        options['--mm-process-config'] = json.dumps(
            {'image': {'max_pixels': 1048576}}, separators=(',', ':'))
        options['--limit-mm-data-per-request'] = json.dumps(
            {'image': 32, 'video': 0}, separators=(',', ':'))
        options['--mm-preprocess-cache-size-mb'] = '4096'
    if '--enable-mixed-chunk' in options or '--max-total-tokens' in options:
        raise RuntimeError('Forbidden experimental server option')
    if pool_token_cap is not None:
        options['--max-total-tokens'] = str(pool_token_cap)
    env = dict(os.environ, **cfg['env'], SGLANG_MODEL_KIND='int3')
    if args.allocator:
        env['PYTORCH_CUDA_ALLOC_CONF'] = args.allocator
    if args.extra_env:
        extra_env=json.loads(args.extra_env)
        if not isinstance(extra_env,dict) or any(
            not isinstance(k,str) or not isinstance(v,str) or
            not k.startswith(('SGLANG_',)) for k,v in extra_env.items()
        ):
            raise ValueError('--extra-env must be a JSON object with SGLANG_ or SGLANG_ string keys and values')
        env.update(extra_env)
    if env.get('SGLANG_LOCAL_METRICS') == '1':
        local_metrics = load('sglang_local_metrics', ROOT/'vendor/local_metrics.py')
        local_metrics.configure_local_metrics(env)
    if image_memory_profile:
        env.setdefault('SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE', '1')
        env.setdefault('SGLANG_MM_ENCODER_MAX_ITEMS', '2')
        env.setdefault('SGLANG_VLM_CACHE_SIZE_MB', '100')
    if auto_hicache_budget:
        allocator = env.get('PYTORCH_CUDA_ALLOC_CONF', '')
        pinned_estimate = budget.estimate_ple_pinned_bytes(ple_bytes, ranks=4,
                                                            allocator=allocator)
        env['SGLANG_HICACHE_AUTO_BUDGET'] = '1'
        env['SGLANG_HICACHE_PLE_ESTIMATE_BYTES'] = str(pinned_estimate)
        env['SGLANG_HICACHE_BUDGET_RECEIPT'] = str(folder/'hicache_memory_budget.json')
        auto_budget_receipt = dict(requested=True, ple_source_bytes=ple_bytes,
            ple_file_count=ple_file_count, estimated_pinned_ple_bytes=pinned_estimate,
            ranks=4, allocator=allocator, receipt_path=str(folder/'hicache_memory_budget.json'))
        options['--hicache-size'] = '1'
        options.pop('--hicache-ratio', None)
    if args.pair_split:
        env['SGLANG_QSA_DCP'] = '1'
        options.update({'--dcp-size':'2','--dcp-comm-backend':'a2a','--page-size':'32'})
    else:
        env.pop('SGLANG_QSA_DCP', None)
    if args.p2p:
        env.pop('NCCL_P2P_DISABLE', None)
    else:
        env['NCCL_P2P_DISABLE'] = '1'
    argv = [cfg['python'], str(ROOT/'source/server_entry.py')]
    for key, value in options.items():
        argv.append(key)
        if isinstance(value, list):
            argv.extend(map(str, value))
        elif value is not None:
            argv.append(str(value))
    (folder/'feature_first_long.json').unlink(missing_ok=True)
    plan = dict(argv=argv, options=options, p2p=args.p2p, hicache=use_hicache,
        hicache_auto_budget=auto_budget_receipt,
        feature_report=feature_report,
        image_memory_profile=image_memory_profile,
        environment={k:env.get(k) for k in ('NCCL_P2P_DISABLE','NCCL_GRAPH_REGISTER',
            'SGLANG_WEIGHT_LOADER_PREFETCH_LOOKAHEAD','SGLANG_QSA_DCP',
            'CUDA_HOME','LIBRARY_PATH','TORCH_CUDA_ARCH_LIST','PYTORCH_CUDA_ALLOC_CONF',
            'SGLANG_INT3_PERSISTENT_WORKSPACE','SGLANG_KV_AUX_RESERVE_MB',
            'SGLANG_DRAFT_SHARED_DENSE','SGLANG_MAMBA_COMPACT_STATE',
            'SGLANG_QWEN4_PLE_INPLACE_SILU',
            'SGLANG_MARLIN_MOE_CHUNK_TOKENS',
            'SGLANG_LOCAL_METRICS','PROMETHEUS_MULTIPROC_DIR','CUDA_LAUNCH_BLOCKING',
            'SGLANG_HICACHE_DRAIN_ON_RESET',
            'SGLANG_PRE_KV_PROFILE','SGLANG_PRE_KV_MEASURED_PEAK',
            'SGLANG_PRE_KV_EXTRA_RESERVE_MIB',
            'SGLANG_PRE_KV_MM_FIXTURE','SGLANG_PRE_KV_GRAPH_RECEIPT',
            'SGLANG_VLM_CACHE_SIZE_MB',
            'SGLANG_QWEN4_MM_DEFER_FEATURE_MOVE','SGLANG_MM_ENCODER_MAX_ITEMS',
            'SGLANG_HICACHE_AUTO_BUDGET','SGLANG_HICACHE_PLE_ESTIMATE_BYTES',
            'SGLANG_HICACHE_BUDGET_RECEIPT','SGLANG_MM_FEATURE_CACHE_MB')},
        start_et=datetime.now(ZoneInfo('America/New_York')).isoformat())
    write(folder/'command.json', plan)
    (folder/'launch.txt').write_text(shlex.join(argv)+'\n')
    print('SGLANG_LAUNCH '+json.dumps(plan), flush=True)
    start = time.monotonic()
    with open_server_log(folder/'server.log') as log:
        process = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
    write(ROOT/'receipts/server.json', dict(pid=process.pid, name=args.name))
    deadline = start + 3600
    while time.monotonic() < deadline:
        if process.poll() is not None:
            stamp('boot_failed', name=args.name, returncode=process.returncode,
                elapsed_s=time.monotonic()-start)
            raise RuntimeError('Server exited during boot; inspect server.log')
        try:
            request('/health', timeout=3)
            break
        except Exception:
            time.sleep(3)
    else:
        stop()
        raise TimeoutError('Server readiness timed out')
    info = request('/get_server_info', timeout=30)
    write(folder/'server_info.json', info)
    if feature_report:
        # The readiness probe completes graph capture. Record free memory before
        # any replay request, with the minimum across all four ranks.
        boot_gpu_snapshot = gpu()
        free_after_graphs_gb = min(row['free_mib'] for row in boot_gpu_snapshot) / 1024
        write(folder/'feature_boot_snapshot.json', dict(
            gpu=boot_gpu_snapshot, free_after_graphs_gb=free_after_graphs_gb,
            captured_et=datetime.now(ZoneInfo('America/New_York')).isoformat()))
        reporter = load('sglang_feature_monitor', ROOT/'vendor/feature_monitor.py')
        feature_lines = reporter.startup_lines(
            plan, draft_path, info, server_log=folder/'server.log',
            admission_step=args.warm_admission_step,
            readiness_snapshot=folder/'feature_boot_snapshot.json')
        with (folder/'server.log').open('a') as log:
            for line in feature_lines:
                print(line, flush=True)
                log.write(line+'\n')
            log.flush()
        monitor_out = folder/'feature_counters.jsonl'
        monitor_log = (folder/'feature_monitor.log').open('a')
        monitor_proc = subprocess.Popen([
            sys.executable, str(ROOT/'vendor/feature_monitor.py'),
            '--endpoint', URL, '--server-pid', str(process.pid),
            '--output', str(monitor_out), '--interval', '60',
            '--server-log', str(folder/'server.log'),
            '--first-long-receipt', str(folder/'feature_first_long.json'),
            '--free-after-graphs-gb', f'{free_after_graphs_gb:.6f}',
            '--capacity-poll-interval', '5'],
            cwd=ROOT, stdout=monitor_log, stderr=subprocess.STDOUT,
            start_new_session=True)
        monitor_log.close()
        write(ROOT/'receipts/feature_monitor.json',
            dict(pid=monitor_proc.pid, server_pid=process.pid, name=args.name,
                 output=str(monitor_out), interval_s=60))
    text = (folder/'server.log').read_text(errors='replace')
    pools = re.findall(r'(?:max_total_num_tokens[=: ]+|KV Cache.*?size[=: ]+)([0-9,]+)', text)
    resolved = []
    def find_pool(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == 'max_total_num_tokens' and isinstance(child, int):
                    resolved.append(child)
                find_pool(child)
        elif isinstance(value, list):
            for child in value:
                find_pool(child)
    find_pool(info)
    stamp('boot_'+args.name, elapsed_s=time.monotonic()-start, gpu=gpu(),
        pool_log_values=pools, resolved_pool_tokens=resolved,
        p2p=args.p2p, hicache=args.hicache)


def smoke(args):
    b = load('sglang_smoke_source', ROOT/'vendor/boot_int3.py')
    results = []
    for label, payload in zip(('text','image'), b.boot_smoke_requests()):
        start = time.monotonic()
        response = request('/v1/chat/completions', payload, timeout=300)
        write(ROOT/'results'/args.name/(label+'_reply.json'), response)
        content = b.require_final_reply(response, label)
        results.append(dict(kind=label, text=content, elapsed_s=time.monotonic()-start))
    stamp('smoke_'+args.name, replies=results, gpu=gpu())


def correctness(args):
    cfg = json.loads((ROOT/'receipts/runtime_config.json').read_text())
    stage = args.action
    out = ROOT/'results'/args.name
    argv = [cfg['python'],str(ROOT/'vendor/correctness_sglang.py'),
        '--stage',stage,'--endpoint',URL,'--out',str(out),
        '--cases',str(args.correctness_cases),'--churn',str(args.churn),'--timeout','3600',
        '--min-context',str(args.correctness_min_context),
        '--max-context',str(args.correctness_max_context),
        '--noise-result-name',args.noise_result_name]
    if getattr(args, 'shared_host_churn', False):
        argv.append('--shared-host-churn')
    if getattr(args, 'parallel_score_checks', False):
        if stage != 'host' or not getattr(args, 'shared_host_churn', False):
            raise ValueError('--parallel-score-checks requires host --shared-host-churn')
        argv.append('--parallel-score-checks')
    if stage == 'noise':
        histories = args.correctness_histories or 'inputs/replay_corpus_common_100k.jsonl'
        histories_path = Path(histories)
        if histories_path.is_absolute():
            raise ValueError('--correctness-histories must be ROOT-relative')
        resolved_histories = (ROOT/histories_path).resolve()
        if ROOT not in resolved_histories.parents:
            raise ValueError('--correctness-histories must stay inside sglang')
        argv += ['--histories',str(resolved_histories)]
    else:
        source = ROOT/'results'/args.noise_dir
        argv += ['--prepared',str(source/'prepared_cases.json'),
                 '--noise-result',str(source/args.noise_result_name)]
    if stage == 'review-host':
        argv += ['--review-source',str(ROOT/args.review_source)]
    r = subprocess.run(argv, env=dict(os.environ, **cfg['env']), cwd=ROOT, timeout=3660)
    result_path = out/'result.json'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        stamp(args.action+'_'+args.name, status=result['status'],
            elapsed_s=result.get('elapsed_s'), noise_floor=result.get('noise_floor'),
            cases=[{k:v for k,v in c.items() if k not in ('host_score','cold_score','alone','mixed')}
                   for c in result['cases']])
    if r.returncode:
        raise RuntimeError('Correctness probe failed: '+str(r.returncode))


def replay(args):
    module = load('sglang_replay', ROOT/'vendor/replay_sglang.py')
    result = module.run_replay(URL, ROOT/'inputs/replay_corpus_common_100k.jsonl',
        args.workers, args.seconds, ROOT/'results'/args.name,
        return_prompt_token_ids=args.return_prompt_token_ids)
    result['return_prompt_token_ids'] = args.return_prompt_token_ids
    server = json.loads((ROOT/'receipts/server.json').read_text())
    command = ROOT/'results'/server['name']/'command.json'
    info = command.with_name('server_info.json')
    result['serving_profile'] = dict(name=server['name'],command=json.loads(command.read_text()),
        command_sha256=digest(command),server_info_sha256=digest(info),
        replay_driver_sha256=digest(ROOT/'vendor/replay_sglang.py'),
        return_prompt_token_ids=args.return_prompt_token_ids)
    write(Path(result['result_path']),result)
    stamp('replay_'+args.name, status=result['status'], workers=args.workers,
        seconds=result.get('elapsed_s'), generation_tok_s=result.get('generation_tok_s'),
        prefill_tok_s=result.get('prefill_tok_s'), errors=len(result.get('errors',[])))
    if result['status'] != 'completed':
        raise RuntimeError('Replay arm did not complete cleanly; inspect its saved trace')


def capacity(args):
    """Record physical API rows, virtual scheduler slots, and boot headroom."""
    module = load('sglang_capacity', ROOT/'vendor/correctness_sglang.py')
    info = request('/server_info', timeout=30)
    resolved = module.resolve_pool_capacity(info, request('/metrics', timeout=30))
    server = json.loads((ROOT/'receipts/server.json').read_text())
    command = json.loads((ROOT/'results'/server['name']/'command.json').read_text())
    inventory = gpu()
    log = (ROOT/'results'/server['name']/'server.log').read_text(errors='replace')
    graph_lines = [line for line in log.splitlines()
        if 'Capture target verify CUDA graph begin.' in line or
           'Capture draft decode CUDA graph begin.' in line or
           'Capture draft extend CUDA graph begin.' in line]
    row = dict(server=server['name'], virtual_pool_tokens=resolved['tokens'],
        capacity=resolved, gpu=inventory,
        min_free_gb=min(x['free_mib'] for x in inventory)/1024,
        requested_running=command['options'].get('--max-running-requests'),
        resolved_running=info.get('max_running_requests'),
        fraction=command['options'].get('--mem-fraction-static'),
        mamba_slots=command['options'].get('--max-mamba-cache-size'),
        graph_sizes=command['options'].get('--cuda-graph-bs-decode'),
        graph_capture_lines=graph_lines,
        command_sha256=digest(ROOT/'results'/server['name']/'command.json'))
    write(ROOT/'results'/args.name/'capacity.json', row)
    stamp('capacity_'+args.name, **row)


def first_long(args):
    module = load('sglang_first_long', ROOT/'vendor/replay_sglang.py')
    item = json.loads((ROOT/'results/noise_alloc/prepared_cases.json').read_text())['cases'][0]
    before = gpu()
    start = time.monotonic()
    ids, image_count = module.compact_image_ids(item['ids'])
    if image_count != len(item['media']):
        raise ValueError('First long request image count differs from rendered prompt')
    payload = dict(input_ids=ids,image_data=item['media'],return_prompt_token_ids=False,
        cache_salt='sglang-production-first-'+str(time.time_ns()),
        sampling_params=dict(temperature=0,sampling_seed=502,max_new_tokens=16,ignore_eos=True))
    response = request('/generate',payload,timeout=600)
    write(ROOT/'results'/args.name/'response.json',response)
    if not response.get('output_ids') or (response.get('meta_info') or {}).get('error'):
        raise RuntimeError('First long prefill did not return generated tokens')
    server = json.loads((ROOT/'receipts/server.json').read_text())
    server_command = ROOT/'results'/server['name']/'command.json'
    feature_report = (server_command.exists()
                      and json.loads(server_command.read_text()).get('feature_report') is True)
    if feature_report:
        receipt = ROOT/'results'/server['name']/'feature_first_long.json'
        write(receipt, dict(status='PASS', case_id=item['id'], prompt_tokens=len(item['ids']),
            completed_et=datetime.now(ZoneInfo('America/New_York')).isoformat()))
    stamp('first_long_'+args.name,status='PASS',case_id=item['id'],
        prompt_tokens=len(item['ids']),elapsed_s=time.monotonic()-start,
        completion_tokens=len(response['output_ids']),before_gpu=before,gpu=gpu())


def quick(args):
    module = load('sglang_quick', ROOT/'vendor/quick_hot_sglang.py')
    out = ROOT/'results'/args.name
    out.mkdir(parents=True,exist_ok=True)
    reuse_host_preloads = None
    reuse_path = getattr(args, 'reuse_host_preloads', None)
    if reuse_path:
        relative = Path(reuse_path)
        if relative.is_absolute():
            raise ValueError('--reuse-host-preloads must be ROOT-relative')
        reuse_host_preloads = (ROOT/relative).resolve()
        if ROOT not in reuse_host_preloads.parents or not reuse_host_preloads.is_file():
            raise ValueError('--reuse-host-preloads must name an existing file under ROOT')
    if getattr(args, 'feature_report', False):
        if (args.warm_admission_step is not None
                and not 1 <= int(args.warm_admission_step) <= args.workers):
            raise ValueError('warm admission step must be between 1 and workers')
        line = (f"SGLANG_FEATURE staggered_admission "
                f"step={args.warm_admission_step if args.warm_admission_step is not None else 'unavailable'} rank=0")
        print(line, flush=True)
        (out/'feature_startup.log').write_text(line+'\n')
    result = module.run_quick(URL,ROOT/'inputs/replay_corpus_common_100k.jsonl',
        args.workers,seconds=args.seconds,out=out,
        preparedpath=ROOT/'results/quick_hot_prepared.json',warm_timeout=1200,
        warm_admission_step=args.warm_admission_step,
        reuse_host_preloads=reuse_host_preloads)
    server = json.loads((ROOT/'receipts/server.json').read_text())
    command = ROOT/'results'/server['name']/'command.json'
    result['serving_profile'] = dict(name=server['name'],command=json.loads(command.read_text()),
        command_sha256=digest(command),driver_sha256=digest(ROOT/'vendor/quick_hot_sglang.py'))
    write(Path(result['result_path']),result)
    stamp('quick_'+args.name,status=result['status'],workers=args.workers,
        seconds=result['elapsed_s'],metrics=result['metrics'],errors=result['errors'],
        warm_admission=result['warmup']['admission'])
    print('SGLANG_QUICK '+json.dumps(dict(arm=args.name,profile=server['name'],
        workers=args.workers,seconds=result['elapsed_s'],status=result['status'],
        **result['metrics'])),flush=True)
    if result['status'] != 'completed':
        raise RuntimeError('Quick arm did not complete cleanly')


def draft_build(args):
    module = load('sglang_draft_strip', ROOT/'vendor/strip_shared_dense_draft.py')
    destination = ROOT/'qwen3-8-flash-next-mtp-int4'
    result = module.build(ROOT/'draft',destination)
    total = sum(p.stat().st_size for p in destination.rglob('*') if p.is_file())
    write(ROOT/'results'/args.name/'build_receipt.json',result)
    stamp('draft_build',status='READY',directory=str(destination),bytes=total,
        dropped_tensors=result['dropped_tensor_names'])


def draft_upload(args):
    credential = ROOT/'credentials/kaggle.json'
    try:
        subprocess.run([sys.executable,str(ROOT/'vendor/upload_drafter_model.py'),
            '--model-dir',str(ROOT/'qwen3-8-flash-next-mtp-int4'),
            '--credential-file',str(credential),
            '--kaggle-cli',str(ROOT/'tools/kaggle2/bin/kaggle'),
            '--outdir',str(ROOT/'results/drafter_upload')],check=True,timeout=3600)
    finally:
        credential.unlink(missing_ok=True)


def drive_upload(args):
    credential = REMOTE_ROOT + '/driver/credentials/kaggle.json'
    prepare = f"from pathlib import Path; p=Path({(REMOTE_ROOT + '/driver/credentials')!r}); p.mkdir(parents=True, exist_ok=True); p.chmod(0o700)"
    cleanup = f"from pathlib import Path; Path({(REMOTE_ROOT + '/driver/credentials/kaggle.json')!r}).unlink(missing_ok=True)"
    try:
        subprocess.run(SSH+['python3 -c '+shlex.quote(prepare)],check=True,timeout=30)
        subprocess.run(['scp','-i',str(Path.home()/'.ssh/id_rsa'),'-P',str(SSH_PORT),
            '-o','BatchMode=yes','-o','ConnectTimeout=15',
            os.environ.get('KAGGLE_JSON', str(Path.home()/'.kaggle/kaggle.json')),f'{SSH_USER}@{SSH_HOST}:'+credential],
            check=True,timeout=60)
        subprocess.run(SSH+['chmod 600 '+shlex.quote(credential)],check=True,timeout=30)
        remote_step('upload_private_drafter',['draft-upload'],3660)
    finally:
        subprocess.run(SSH+['python3 -c '+shlex.quote(cleanup)],timeout=30,check=False)


def gateway(args):
    import socket
    pidfile = ROOT/'receipts/gateway.json'
    if pidfile.exists():
        old = json.loads(pidfile.read_text())
        if Path('/proc/'+str(old['pid'])).exists():
            stamp('gateway',status='ALREADY_RUNNING',pid=old['pid'])
            return
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1',8001)) == 0:
            raise RuntimeError('Port8001 is already used by an unrecorded process')
    cfg = json.loads((ROOT/'receipts/runtime_config.json').read_text())
    argv = [cfg['python'],str(ROOT.parent/'gateway.py'),
        '--listen-port','8001','--upstream',URL]
    with (ROOT/'logs/gateway.log').open('a') as log:
        proc = subprocess.Popen(argv,cwd=ROOT,env=dict(os.environ,**cfg['env']),
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(pidfile,dict(pid=proc.pid,argv=argv))
    deadline = time.monotonic()+30
    while time.monotonic()<deadline:
        if proc.poll() is not None:
            raise RuntimeError('Metrics gateway exited; inspect its log')
        try:
            with urllib.request.urlopen('http://127.0.0.1:8001/health',timeout=3) as response:
                if response.status == 200:
                    stamp('gateway',status='READY',pid=proc.pid,port=8001,upstream=URL)
                    return
        except Exception:
            time.sleep(1)
    raise TimeoutError('Metrics gateway readiness timed out')


def draft_audit(args):
    """Compare the saved target and draft tensors on CPU only."""
    module = load('sglang_draft_audit', ROOT/'vendor/draft_share_audit.py')
    start = time.monotonic()
    result = module.audit_pair(ROOT/'target', ROOT/'draft/mtp-dense.safetensors')
    result.update(elapsed_s=time.monotonic()-start,
        audit_code_sha256=digest(ROOT/'vendor/draft_share_audit.py'))
    write(ROOT/'results'/args.name/'audit.json', result)
    row = dict(probe='cpu_tensor_comparison', status='IDENTICAL' if result['all_bytes_equal']
        else 'DIFFERENT', elapsed_s=result['elapsed_s'], tensors=result['tensors'],
        source=str(ROOT/'results'/args.name/'audit.json'))
    stamp('draft_share_cpu', **row)
    print('SGLANG_DRAFT_SHARE '+json.dumps(row), flush=True)


def prod_apply(args):
    """Apply reviewed deltas after pair-phase2 to the installed R2 runtime."""
    if any(row['used_mib'] > 100 for row in gpu()):
        raise RuntimeError('Production patch install requires a stopped server')
    cfg = json.loads((ROOT/'receipts/runtime_config.json').read_text())
    site = Path(cfg['site'])
    backup = ROOT/'receipts/production_patch_backup'
    rows = []
    for filename in INT3_SOURCE_FILES:
        relative = 'sglang_int3/' + filename
        source = ROOT/'vendor/int3_source'/filename
        target = site/relative
        saved = backup/relative
        if target.exists() and not saved.exists():
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(target.read_bytes())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        rows.append(dict(path=relative, bytes=target.stat().st_size))
    subprocess.run([sys.executable,str(ROOT/'vendor/apply_shared_dense_mtp_patch.py'),
        str(ROOT/'installed/runtime')],check=True,timeout=60)
    if args.action == 'prekv-profile-apply':
        # This script applies the model-runner hook and the profiled scheduler hook.
        hook_name = 'apply_profiled_pre_kv_hooks.py'
        hook_command = [sys.executable, str(ROOT/'vendor'/hook_name)]
    else:
        hook_name = 'apply_pre_kv_model_runner_hooks.py'
        hook_command = [sys.executable,str(ROOT/'vendor'/hook_name),
            str(site/'sglang/srt/model_executor/model_runner.py'),
            '--receipt-dir',str(ROOT/'receipts/pre_kv_patch_live')]
    subprocess.run(hook_command,check=True,timeout=60)
    if args.action == 'prekv-profile-apply':
        profile_receipt = json.loads(
            (ROOT/'receipts/profiled_pre_kv/receipt.json').read_text()
        )
        native_patch = profile_receipt.get('native_int3_patch')
        expected_native_patch = {
            'path': 'sglang_int3/native_int3/native_int3.py',
            'before_sha256': '47b21543ca9d0748061a575bf2ec7a9407295050cbc2c5ae4012348ff316ec69',
            'after_sha256': '319077fc48ed3dbb19bfda911439fe855772723635ebe1a1e1bd1283e2263bad',
        }
        if not isinstance(native_patch, dict) or any(
            native_patch.get(key) != value for key, value in expected_native_patch.items()
        ):
            raise RuntimeError('Profile receipt does not pin the native INT3 helper redirect')
        rows.append({key: native_patch[key] for key in expected_native_patch})
        subprocess.run([sys.executable, str(ROOT/'vendor/apply_hicache_auto_budget.py')],
            check=True, timeout=60)
    write(ROOT/'receipts/production_int3_files.json', rows)
    stamp('production_patch', status='APPLIED', files=rows, pre_kv_hook=hook_name)


def draft_patch(args):
    if any(row['used_mib'] > 100 for row in gpu()):
        raise RuntimeError('Draft constructor patch requires a stopped server')
    subprocess.run([sys.executable,str(ROOT/'vendor/apply_shared_dense_mtp_patch.py'),
        str(ROOT/'installed/runtime')],check=True,timeout=60)
    stamp('draft_constructor_patch',status='APPLIED')


def watch_cache(args):
    module = load('sglang_watch_replay', ROOT/'vendor/replay_sglang.py')
    out = ROOT/'results'/args.name
    out.mkdir(parents=True,exist_ok=True)
    deadline = time.monotonic()+args.seconds
    with (out/'cache_watch.jsonl').open('a') as stream:
        while time.monotonic()<deadline:
            try:
                snapshot = module._metric_snapshot(URL)
                selected = {k:v for k,v in snapshot['raw_series'].items()
                    if any(s in k for s in ('hicache','mamba','load_back','kv_used','kv_evictable'))
                    and not k.endswith(('_bucket','_created'))}
                row = dict(time_et=datetime.now(ZoneInfo('America/New_York')).isoformat(),
                    metrics=selected,gpu=gpu())
                stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush()
            except Exception as exc:
                stream.write(json.dumps(dict(error=type(exc).__name__+': '+str(exc)[:200]))+'\n')
                stream.flush();break
            time.sleep(min(30,max(0,deadline-time.monotonic())))


def pair_install(args):
    if any(row['used_mib'] > 100 for row in gpu()):
        raise RuntimeError('Pair-split install requires a stopped server')
    config = json.loads((ROOT/'receipts/runtime_config.json').read_text())
    site = Path(config['site'])
    action = 'rollback' if args.action == 'pair-rollback' else 'apply'
    state = ROOT/'receipts/pair_split'
    installer = ROOT.parent/'pair_split/install.py'
    command = [sys.executable, str(installer), action,
        '--runtime-root', str(site), '--state-dir', str(state)]
    subprocess.run(command, check=True, timeout=120)
    if action == 'apply':
        subprocess.run([sys.executable, str(installer), 'verify',
            '--runtime-root', str(site)], check=True, timeout=120)
    stamp('pair_split_install', mode=action, installer=str(installer), state_dir=str(state))


def budget(stage):
    if not INSTANCE_ID:
        raise RuntimeError('Set --instance-id or SGLANG_INSTANCE_ID before a budget check')
    r = subprocess.run([VAST_CLI,'show','instance',str(INSTANCE_ID),'--raw'],
        capture_output=True, text=True, check=True, timeout=30)
    raw = json.loads(r.stdout)
    raw = raw[0] if isinstance(raw,list) else raw
    raw = raw.get('instances',[raw])[0]
    row = {k:raw.get(k) for k in ('id','start_date','duration','actual_status','dph_total',
        'num_gpus','gpu_name','inet_down_cost','inet_up_cost')}
    row.update(stage=stage, checked_et=datetime.now(ZoneInfo('America/New_York')).isoformat())
    row['compute_cost_usd'] = row['duration']/3600*row['dph_total']
    write(ROOT/'receipts'/('budget_'+stage+'.json'), row)
    if row['actual_status'] != 'running' or row['num_gpus'] != 4 or row['gpu_name'] != 'L4':
        raise RuntimeError('Vast control-plane hardware or status differs')
    if row['compute_cost_usd'] >= 24:
        raise RuntimeError('No new run: rental cost is too near the main $25 guard')
    print('SGLANG_BUDGET '+json.dumps(row), flush=True)
    return row


def sync_results():
    snapshot = 'snapshot_'+str(time.time_ns())
    remote_driver_root = REMOTE_ROOT + '/driver'
    code = (f"import pathlib,hashlib,json,shutil; r=pathlib.Path({remote_driver_root!r}); "
        "s=r/'exports'/"+repr(snapshot)+"; s.mkdir(parents=True); "
        "[shutil.copytree(r/d,s/d,ignore=shutil.ignore_patterns('hash_manifest.json')) "
        "for d in ['results','logs','receipts']]; "
        "files={str(p.relative_to(s)):hashlib.sha256(p.read_bytes()).hexdigest() "
        "for p in s.rglob('*') if p.is_file()}; "
        "(s/'hash_manifest.json').write_text(json.dumps(files,sort_keys=True)); "
        "print(len(files))")
    subprocess.run(SSH+['python3 -c '+shlex.quote(code)], check=True,
                   stdout=subprocess.DEVNULL, timeout=30)
    local = ROOT/'results/host'
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync','-az','-e',shlex.join(SSH[:-1]),
        f'{SSH_USER}@{SSH_HOST}:{remote_driver_root}/exports/{snapshot}/',str(local)+'/'],
        check=True, timeout=300)
    manifest = json.loads((local/'hash_manifest.json').read_text())
    failed = [name for name, sha in manifest.items() if digest(local/name) != sha]
    if failed:
        raise RuntimeError('Result copy hash mismatch: '+str(failed))
    row = dict(files=len(manifest), all_sha256_match=True,
        snapshot=snapshot, checked_et=datetime.now(ZoneInfo('America/New_York')).isoformat())
    write(ROOT/'receipts/last_sync.json', row)
    print('SGLANG_SYNC '+json.dumps(row), flush=True)
    return row


def remote_step(stage, argv, timeout):
    budget(stage)
    command = f"cd {shlex.quote(REMOTE_ROOT)} && " + shlex.join(['python3','-u','driver/host_driver.py',
        '--host',SSH_HOST,'--port',str(SSH_PORT),'--root',REMOTE_ROOT,
        '--server-host',SERVER_HOST,'--server-port',str(SERVER_PORT)]+argv)
    write(ROOT/'receipts'/('next_'+stage+'.json'),dict(command=command))
    path = ROOT/'logs'/('remote_'+stage+'.log')
    with path.open('w') as f:
        r = subprocess.run(SSH+[command], stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    sync_results()
    if stage.startswith('replay_'):
        report_results()
    print('SGLANG_REMOTE_STEP '+json.dumps(dict(stage=stage,returncode=r.returncode,
        log=str(path))), flush=True)
    if r.returncode:
        raise RuntimeError('Remote stage failed: '+stage)


def report_results():
    module = load('sglang_analyze', ROOT/'vendor/analyze_results.py')
    output = module.write_outputs(ROOT)
    print('SGLANG_REPORT '+json.dumps(output['paths']),flush=True)


def make_hashes():
    files = {str(p.relative_to(ROOT)):digest(p)
        for d in ['results','logs','receipts'] for p in (ROOT/d).rglob('*')
        if p.is_file() and p.name != 'hash_manifest.json'}
    write(ROOT/'results/hash_manifest.json', files)
    print('SGLANG_HASHES '+json.dumps(dict(files=len(files))), flush=True)


def drive_baseline():
    deadline = time.monotonic()+2400
    while time.monotonic()<deadline:
        probe = subprocess.run(SSH+['test -f '+shlex.quote(REMOTE_ROOT+'/driver/results/install.json')],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        if probe.returncode == 0:
            break
        print('SGLANG_WAIT '+json.dumps(dict(stage='exact_runtime_install',
            time_et=datetime.now(ZoneInfo('America/New_York')).isoformat())), flush=True)
        time.sleep(30)
    else:
        raise TimeoutError('Runtime install did not finish')
    remote_step('boot_baseline90', ['boot','--name','baseline90_off','--slots','32',
        '--mamba-slots','128','--memory-fraction','0.90'], 3700)
    remote_step('smoke_baseline90', ['smoke','--name','baseline90_off'], 660)
    print('SGLANG_BASELINE_READY '+json.dumps(dict(status='smoke_done')), flush=True)


def drive_p2p():
    deadline = time.monotonic()+2400
    while time.monotonic()<deadline:
        log = (ROOT/'logs/drive_baseline.log').read_text(errors='replace')
        if 'SGLANG_BASELINE_READY ' in log:
            break
        if 'Traceback (most recent call last)' in log:
            raise RuntimeError('Baseline driver stopped; inspect its saved evidence')
        time.sleep(15)
    else:
        raise TimeoutError('Baseline driver did not finish')
    remote_step('stop_baseline', ['stop'], 120)
    remote_step('boot_p2p90', ['boot','--name','p2p90_off','--p2p','--slots','32',
        '--mamba-slots','128','--memory-fraction','0.90'], 3700)
    remote_step('smoke_p2p90', ['smoke','--name','p2p90_off'], 660)
    remote_step('smoke_p2p90_repeat', ['smoke','--name','p2p90_off_repeat'], 660)
    remote_step('noise_p2p', ['noise','--name','noise_p2p'], 3700)
    print('SGLANG_P2P_NOISE_READY '+json.dumps(dict(status='noise_done')), flush=True)


def drive_profile(args):
    argv = ['boot','--name',args.name,'--slots',str(args.slots),
        '--mamba-slots',str(args.mamba_slots),'--memory-fraction',str(args.memory_fraction),
        '--prefill-chunk',str(args.prefill_chunk)]
    if getattr(args, 'feature_report', False):
        argv.append('--feature-report')
    if getattr(args, 'image_memory_profile', False):
        argv.append('--image-memory-profile')
    if args.p2p:
        argv.append('--p2p')
    if args.hicache:
        argv += ['--hicache','--hicache-gb',str(args.hicache_gb)]
    if args.extra_options:
        argv += ['--extra-options', args.extra_options]
    if args.allocator:
        argv += ['--allocator', args.allocator]
    if args.pair_split:
        argv.append('--pair-split')
    remote_step('boot_'+args.name, argv, 3700)
    remote_step('smoke_'+args.name, ['smoke','--name',args.name], 660)
    if args.pair_split:
        remote_step('compare_'+args.name, ['compare','--name','compare_'+args.name,
            '--noise-dir',args.noise_dir],3700)
    if args.hicache:
        remote_step('host_'+args.name, ['host','--name','host_'+args.name,
            '--noise-dir',args.noise_dir],3700)
    elif args.reuse_noise:
        remote_step('compare_'+args.name, ['compare','--name','compare_'+args.name,
            '--noise-dir',args.noise_dir],3700)
    else:
        remote_step('noise_'+args.name, ['noise','--name','noise_'+args.name],3700)


def drive_hicache(args):
    deadline = time.monotonic()+3800
    result_path = ROOT/'results/host/results'/args.noise_dir/'result.json'
    while time.monotonic()<deadline:
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result.get('status') != 'PASS':
                raise RuntimeError('Noise probe did not pass; inspect its receipt')
            break
        log = (ROOT/'logs/drive_p2p2048.log').read_text(errors='replace')
        if 'Traceback (most recent call last)' in log:
            raise RuntimeError('Noise driver stopped; inspect its saved evidence')
        time.sleep(10)
    else:
        raise TimeoutError('Noise probe did not finish')
    remote_step('stop_before_hicache', ['stop'], 120)
    drive_profile(args)


def drive_replays(args):
    if args.gate_file:
        gate_file = ROOT/args.gate_file
        deadline = time.monotonic()+3700
        while not gate_file.exists():
            if time.monotonic()>deadline:
                raise TimeoutError('Replay gate file did not arrive')
            time.sleep(10)
        gate = json.loads(gate_file.read_text())
        if gate.get('status') != 'PASS':
            raise RuntimeError('Replay correctness gate did not pass')
    if args.replay_smoke:
        remote_step('replay_'+args.name+'_smoke', ['replay','--name',args.name+'_smoke',
            '--workers','12','--seconds','30'],330)
    workers = [int(value) for value in args.worker_list.split(',')]
    for count in workers:
        if count not in (12,20,24,32):
            raise ValueError('Replay queue has an unsupported worker count')
        name = args.name+'_'+str(count)
        remote_step('replay_'+name, ['replay','--name',name,
            '--workers',str(count),'--seconds',str(args.seconds)],args.seconds+300)
        if (ROOT/'receipts/yield_after_arm').exists():
            stamp('queue_boundary', name=name, reason='CPU handoff requested the next arm boundary')
            break


def main():
    global INSTANCE_ID
    global SSH, SSH_HOST, SSH_PORT, SSH_USER, REMOTE_ROOT, SERVER_HOST, SERVER_PORT, URL
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['fetch','install','resume-install','boot','smoke','stop','info','watch','sync','budget','hashes','report','noise','host','compare','review-host','replay','capacity','first-long','quick','draft-build','draft-upload','drive-upload','gateway','draft-audit','prod-apply','draft-patch','pair-apply','pair-phase2','pair-rollback','prekv-profile-apply','drive-baseline','drive-p2p','drive-profile','drive-queue','drive-hicache','drive-replays','remote'])
    p.add_argument('--instance-id', default=INSTANCE_ID, help='Vast instance ID for budget checks')
    p.add_argument('--host', default=SSH_HOST, help='SSH host name or address')
    p.add_argument('--port', type=int, default=SSH_PORT, help='SSH port')
    p.add_argument('--root', default=REMOTE_ROOT, help='remote work directory')
    p.add_argument('--server-host', default=SERVER_HOST, help='SGLang API host')
    p.add_argument('--server-port', type=int, default=SERVER_PORT, help='SGLang API port')
    p.add_argument('--name', default='baseline')
    p.add_argument('--draft-directory', default='draft')
    p.add_argument('--hicache', action='store_true')
    p.add_argument('--hicache-auto-budget', action='store_true',
        help='enable HiCache and size its host pool after model load from cgroup headroom')
    p.add_argument('--p2p', action='store_true')
    p.add_argument('--slots', type=int, default=32)
    p.add_argument('--mamba-slots', type=int, default=128)
    p.add_argument('--hicache-gb', type=int, default=20)
    p.add_argument('--pool-token-cap', type=int, default=None,
        help='set the physical KV row cap; pair-split caps must align to 32 rows')
    p.add_argument('--memory-fraction', type=float, default=.94)
    p.add_argument('--extra-options')
    p.add_argument('--extra-env')
    p.add_argument('--allocator')
    p.add_argument('--feature-report', action='store_true',
        help='report feature settings and sample native server metrics every minute')
    p.add_argument('--image-memory-profile', action='store_true',
        help='match the production image limits and report measured multimodal profile memory')
    p.add_argument('--pair-split', action='store_true')
    p.add_argument('--noise-dir', default='noise_p2p')
    p.add_argument('--reuse-noise', action='store_true')
    p.add_argument('--review-source')
    p.add_argument('--churn', type=int, default=24)
    p.add_argument('--shared-host-churn', action='store_true',
        help='prime all host cases, then use one shared KV-pool-sized churn wave')
    p.add_argument('--parallel-score-checks', action='store_true',
        help='run shared host score checks with at most three concurrent requests')
    p.add_argument('--correctness-histories')
    p.add_argument('--correctness-min-context', type=int, default=20000)
    p.add_argument('--correctness-max-context', type=int, default=99488)
    p.add_argument('--correctness-cases', type=int, default=3)
    p.add_argument('--noise-result-name', default='noise_result.json')
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--warm-admission-step', type=int, default=None,
        help='preload this many histories at a time; default admits all workers together')
    p.add_argument('--reuse-host-preloads',
        help='ROOT-relative shared_host_preloads.json from a completed host churn wave')
    p.add_argument('--worker-list', default='12,20,24,32')
    p.add_argument('--gate-file')
    p.add_argument('--replay-smoke', action='store_true')
    p.add_argument('--seconds', type=int, default=600)
    p.add_argument('--no-return-prompt-token-ids', dest='return_prompt_token_ids',
        action='store_false', default=True,
        help='omit full prompt IDs from each native stream event during replay')
    p.add_argument('--prefill-chunk', type=int, default=2048)
    p.add_argument('--remote-argv')
    p.add_argument('--wall-time', type=int, default=3700)
    args = p.parse_args()
    INSTANCE_ID = args.instance_id
    SSH_HOST, SSH_PORT, REMOTE_ROOT = args.host, args.port, args.root
    SERVER_HOST, SERVER_PORT = args.server_host, args.server_port
    URL = f'http://{SERVER_HOST}:{SERVER_PORT}'
    SSH = ssh_command(SSH_HOST, SSH_PORT, SSH_USER)
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'logs').mkdir(exist_ok=True)
    if args.action in ('fetch','install','stop'):
        globals()[args.action]()
    elif args.action in ('boot','smoke'):
        globals()[args.action](args)
    elif args.action == 'sync':
        sync_results()
    elif args.action == 'budget':
        budget(args.name)
    elif args.action == 'hashes':
        make_hashes()
    elif args.action == 'report':
        report_results()
    elif args.action in ('noise','host','compare','review-host'):
        correctness(args)
    elif args.action == 'replay':
        replay(args)
    elif args.action == 'watch':
        watch_cache(args)
    elif args.action == 'prekv-profile-apply':
        prod_apply(args)
    elif args.action == 'capacity':
        capacity(args)
    elif args.action == 'first-long':
        first_long(args)
    elif args.action == 'quick':
        quick(args)
    elif args.action == 'draft-build':
        draft_build(args)
    elif args.action == 'draft-upload':
        draft_upload(args)
    elif args.action == 'drive-upload':
        drive_upload(args)
    elif args.action == 'gateway':
        gateway(args)
    elif args.action == 'draft-audit':
        draft_audit(args)
    elif args.action == 'prod-apply':
        prod_apply(args)
    elif args.action == 'draft-patch':
        draft_patch(args)
    elif args.action in ('pair-apply','pair-phase2','pair-rollback'):
        pair_install(args)
    elif args.action == 'drive-baseline':
        drive_baseline()
    elif args.action == 'drive-p2p':
        drive_p2p()
    elif args.action == 'drive-profile':
        drive_profile(args)
    elif args.action == 'drive-queue':
        drive_profile(args)
        drive_replays(args)
    elif args.action == 'drive-hicache':
        drive_hicache(args)
    elif args.action == 'drive-replays':
        drive_replays(args)
    elif args.action == 'remote':
        remote_step(args.name, json.loads(args.remote_argv), args.wall_time)
    elif args.action == 'resume-install':
        resume_install()
    else:
        text = request('/metrics')
        print(text)


if __name__ == '__main__':
    main()
