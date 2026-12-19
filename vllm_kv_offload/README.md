# vLLM Hybrid KV & Recurrent-State Offloading

Portable three-stage source port extending vLLM's native `OffloadingConnector`
for hybrid sparse-attention + recurrent (GDN/Mamba) serving on multi-GPU TP4
hosts. Idle GPU KV blocks and completed recurrent checkpoints are stored in a
bounded pinned host RAM pool and reloaded on prefix reuse without re-prefill,
preserving the native connector's bounded cache and transfer-completion rules.

Read [INTEGRATION.md](INTEGRATION.md) for the exact installation sequence and
runtime flags, [REVIEW.md](REVIEW.md) for architecture limits and failure
modes, and [evidence/SUMMARY.md](evidence/SUMMARY.md) for the 4× L4 proof
receipts.

## Exact vLLM Base

- **Upstream commit:** `e9757321527ca1ecd514c07c1418dd2c53da3d19`
- **Version string:** `0.29.1rc1.dev573+ge97573215`
- **Base identity receipt:** [evidence/base_identity.json](evidence/base_identity.json)

The tested base is a custom composed runtime on that commit with recurrent
prefix retention and model-specific cache support. `src/base/` provides the 36
reference input files, `src/final/` provides the 39 patched output files, and
`src/context/` includes the two referenced helper modules. These are focused
source subsets rather than a full vLLM wheel.

Dry-run check against an existing vLLM checkout (`VLLM_ROOT` contains `vllm/`):

```bash
git -C "$VLLM_ROOT" rev-parse HEAD
python -c 'import importlib.metadata as m; print(m.version("vllm"))'
python src/install.py --root "$VLLM_ROOT" --report install_check.json
```

The installer verifies patch application in a temporary copy by default and
writes no changes unless `--apply` is passed.

## Scope: Verified vs. Unverified

| Verified for this source | Out of scope / not yet verified |
|---|---|
| **4× NVIDIA L4, TP4, MTP off.** Four matched histories after stride & capacity repairs: **512/512** output token IDs and **16/16** recorded log-probs matched exactly. | **MTP2 speculative decoding** (in progress). Earlier 12-history MTP2 reload tests proved host reload but failed exact output / first-logprob parity. |
| **1,220/1,220** required saved cache pages matched byte-for-byte across all 4 TP ranks in an independent logical-owner comparison (raw sparse-attention ring pages recorded separately and excluded). | TP1, other GPU architectures, and 6× A100 topologies. |
| Guarded 600 s async replay (32 turn records, 0 errors) plus unguarded normal async replays at 12, 20, and 24 workers (600 s each, 0 errors; best mixed full-history rate **310.96 gen tok/s** at 24 workers). | General task accuracy across arbitrary models or whole-server long-run host memory bounds. |

See [evidence/SUMMARY.md](evidence/SUMMARY.md). The four-history diagnostic
used an explicit GPU-only prefix reset while retaining host cache; CPU tests
alone do not replace GPU validation on a new base.

## Applying the Three Patch Stages

Apply the stages in strict order on a saved checkout (server stopped):

```bash
python src/install.py --root "$VLLM_ROOT" --apply --report install_result.json
```

1. **`src/01_rebased_port.patch`** — Packed per-group native offload transfers and completed recurrent checkpoint hooks (13 files).
2. **`src/02_reload_stride.patch`** — Fixes recurrent row stride selection (`2,924,544` bytes actual vs. `458,752` bytes old width) and intra-group overlap checks (`worker.py`).
3. **`src/03_host_capacity.patch`** — Preserves full per-layer group byte sizes before scheduler flattening so the scheduler cannot address out-of-range host slots (`kv_cache_utils.py`, `config.py`).

See [INTEGRATION.md](INTEGRATION.md) for all required environment flags;
`--kv-offloading-size` alone does not enable the recurrent checkpoint path.
Keep MTP off when validating this port.

## Bounded Host Cache Sizing

The host pool allocates once at startup and never grows with turn count.
`--kv-offloading-size N` sets the total pool size in **GiB across all TP ranks**
(mapped to `kv_connector_extra_config.cpu_bytes_to_use`, LRU eviction by
default):

- `src/final/vllm/v1/kv_offload/cpu/spec.py:120` computes
  `num_chunks = int(cpu_bytes_to_use) // aligned_kv_bytes_per_chunk`.
- `src/final/vllm/v1/kv_offload/cpu/shared_offload_region.py:108,141,148`
  allocates and maps the fixed `num_chunks * row_stride` region once.
- `src/final/vllm/v1/kv_offload/cpu/manager.py:303-327` evicts idle unpinned
  entries on demand and skips stores cleanly if slots are pinned (falling back
  to standard prefix miss / re-prefill).

Sizing rule (count shared allocations once, keeping at least 12–16 GiB reserve
and starting around 2 GiB/rank = 8 GiB total for TP4):

```text
host_cache_bytes = memory_limit
                 - (weights / pinned PLE tables
                    + measured peak of server and client processes
                    + fixed reserve)
```

Monitor cgroup memory (`memory.current`, `anon`, `file`, `shmem`,
`memory.events`, and process RSS) per minute on Linux with the stdlib-only
watcher:

```bash
python scripts/host_memory_watch.py --root-pid "$SERVER_PID" --interval 60 >> host_memory.jsonl
```

## CPU Test Suite (30 Tests)

Requires only Python 3.12+, `git`, and `pytest` (no GPU, PyTorch, weights, or
task data):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider vllm_kv_offload/tests
```

The packaged suite runs 30 regression tests covering patch idempotency and
proven SHA-256 parity (`test_install.py`), recurrent stride and host capacity
bounds (`test_layout_and_capacity.py`), checkpoint boundaries
(`test_checkpoint.py`, `test_store_boundary.py`, `test_snapshot_default.py`),
host cache policy (`test_host_cache.py`), and cgroup memory monitoring
(`test_memory_watch.py`).

## Package Layout

| Path | Purpose |
|---|---|
| `INTEGRATION.md` | Base verification, changed paths, runtime flags, host memory limits, and GPU verification protocol. |
| `REVIEW.md` | Architecture review, root-cause notes for stride/capacity bugs, and open MTP2 design constraints. |
| `src/01_rebased_port.patch` | Packed native offload and recurrent checkpoint hooks. |
| `src/02_reload_stride.patch` | Actual recurrent row stride and intra-group overlap checks. |
| `src/03_host_capacity.patch` | Full group byte size preservation before scheduler flattening. |
| `src/install.py` | Three-stage installer with dry-run mode and JSON diagnostics. |
| `src/base/`, `src/final/`, `src/context/` | Reference pre-patch, post-patch, and custom helper snapshots. |
| `src/source_map.json` | Stage-level file list and provenance SHA-256 digests. |
| `tests/` | 30 standalone CPU regression tests. |
| `evidence/` | Proof summary and redacted 4× L4 JSON receipts. |
| `scripts/host_memory_watch.py` | Stdlib-only Linux cgroup & RSS memory monitor. |
| `scripts/scan_package.py` | Offline secret/PII/path package scanner. |
| `RENAMES.md`, `REDACTIONS.json`, `MANIFEST.json` | Provenance path mapping, comment redactions, and file manifest. |
