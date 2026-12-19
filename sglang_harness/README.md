# SGLang Serving Optimizations (4× NVIDIA L4)

Curated SGLang inference optimization stack for hybrid sparse-attention +
recurrent (Mamba/GDN) models with INT3 target weights, INT4 MTP2 speculative
drafting, FP8 KV cache, and HiCache host offloading on 4× NVIDIA L4 (Ada
Lovelace SM89, TP4 / EP4 / PP1 / DCP2, P2P disabled, 131,072-token context).

## Modules

- **[`pair_split/`](pair_split/)** — QSA (Qwen Sparse Attention) pair-split
  Decode Context Parallelism (DCP2) across paired TP4 ranks. Splits both main
  KV cache pages (`slot s → rank s % 2, physical row s // 2`) and the
  compressed indexer cache (4 raw slots/group → `rank g % 2`), merges partial
  attention via LSE exchange, and translates virtual↔physical rows across
  HiCache host backup/restore. Includes exact-hash installer (`install.py`),
  `pair_split_driver.py`, P2P collective probe, and CPU tests.
- **[`compact_mamba/`](compact_mamba/)** — Two-state compact Mamba recurrent
  slot policy (`SGLANG_MAMBA_COMPACT_STATE=1`, 64 GPU slots for 32 running
  requests instead of 128+) with private running-slot copies, direct HiCache
  host-checkpoint restoration, and queued load-lock tracking for concurrent
  branch restores. Composes deterministically on top of `pair_split/`.
- **[`driver/vendor/qsa_native_fp8_conversion.py`](driver/vendor/qsa_native_fp8_conversion.py)**
  & **[`driver/vendor/apply_qsa_native_fp8_conversion.py`](driver/vendor/apply_qsa_native_fp8_conversion.py)** —
  Opt-in Ada Lovelace (SM89) native packed FP8 E4M3→FP16→BF16 inline PTX
  conversion (`cvt.rn.f16x2.e4m3x2`) with signed canonical NaN bit restoration
  (`0x7fc0`), SM89 capability gating, and per-minute captured-kernel atomic
  usage telemetry.
- **[`driver/vendor/`](driver/vendor/)** — Late runtime overlays and host
  benchmarking tools: INT3 routed MoE persistent workspace aliasing & 512-row
  prefill chunking (`int3_source/`), TP4 local top-1 draft selection &
  extend-before-head (`draft_selection.py`), shared pinned host token
  embeddings (`host_token_embedding_helper.py`), byte-budgeted HiCache
  allocation, draft compressed-key host backup (`apply_qsa_draft_backup_patch.py`),
  and matched 600-second replay & fixed-score correctness clients
  (`replay_sglang.py`, `correctness_sglang.py`).
- **[`profiles/`](profiles/)** — Saved 4×L4 server launch configurations
  (`production_l4x4.json`, `kaggle_phase2_free090.json`, and opt-in
  `compact_memory_speed_l4x4.json`).
- **[`docs/`](docs/)** —
  [Architecture](docs/ARCHITECTURE.md),
  [Measured Results & Ada FP8 PTX Microbenchmark](docs/RESULTS.md),
  [Memory & Speed Feature Switches](docs/MEMORY_SPEED_PORT.md), and
  [Known Issues & Open Accuracy Gates](docs/KNOWN_ISSUES.md).

## Key Measurements (4× NVIDIA L4, TP4/EP4/DCP2/MTP2)

| Profile / Study | Virtual KV Pool | Matched 600s Decode Rate | Notes & Status |
|---|---:|---:|---|
| Saved baseline (`production_l4x4.json`) | 650,880 tokens (925 MiB free/GPU) | 373.44 tok/s (24w) · 435.16 tok/s (32w) | Production baseline; zero errors; completed 40-task eval in 1.77 h (300.7 tok/s server decode). |
| Combined compact + native FP8 (`compact_memory_speed_l4x4.json`) | **1,031,488 tokens (+58.5%)** (1,045 MiB free/GPU) | **414.05 tok/s (+10.9%, 24w)** · **453.11 tok/s (+4.1%, 32w)** | Opt-in; 0 errors/retractions; 5,632/5,632 bit-exact cold log-probs; short decode accuracy gate remains open. |
| Isolated `_dcp_sparse_attention` Ada FP8 PTX | — | **1.017 → 0.350 ms** (72r, **-65.6% / 2.90×**) · **1.018 → 0.359 ms** (96r, **-64.8% / 2.84×**) | 4×L4 cold-cache median; registers 221 → 158 (0 spills); all 256 E4M3 codes bit-exact; opt-in pending per-graph shadow-assessor isolation. |

See [docs/RESULTS.md](docs/RESULTS.md) and [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)
for full methodology, receipts, and caveats.

## Running CPU Tests

No GPU, model weights, or private archives are required for the unit and patch
verification suites (tests that optionally inspect an external sealed phase-2
tarball skip cleanly unless `SGLANG_PHASE2_ARCHIVE` is set):

```bash
python3 -m pip install -r sglang_harness/requirements-cpu.txt

for suite in pair_split/tests compact_mamba/tests driver/tests; do
  PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider \
    --import-mode=importlib -o "pythonpath=sglang_harness" \
    "sglang_harness/$suite" || exit 1
done
```
