# ARC-AGI-2 Inference Systems Showcase

Curated public release of **Seth Moudry's** LLM inference optimization, hybrid
KV/recurrent-state offloading, and low-precision serving systems code from
**ARC Prize 2026 — ARC-AGI-2** (**Silver Medal, 55 / 3,543 teams, Top 1.6%**;
reached Top 10 independently before teaming with Kaggle Grandmasters
`khahuras` and `Chris Deotte`).

All serving engines ran under strict Kaggle-like constraints: **4× NVIDIA L4
(24 GB Ada Lovelace SM89, no GPU P2P)**, TP4 / EP4 / PP1, 131K context,
INT3 routed-MoE target weights, INT4 MTP2 speculative drafting, FP8 E4M3 KV
cache, and hybrid sparse-attention (QSA) + recurrent (Mamba/GDN) prefix reuse.

> **Scope & Ownership:** This repository publishes **only Seth Moudry's own
> authored ML-systems modules, patches, CPU tests, and redacted proof
> receipts** (`sglang_harness/` and `vllm_kv_offload/`). Private competition
> repositories, model weights, dataset files, and teammates' notebooks, prompts,
> and solver/model handoffs are intentionally excluded.

---

## Verified Results & Code Map

Every reported number below maps directly to its implementation and redacted
receipt in this repository, including open caveats where GPU validation was
intentionally kept opt-in:

| System Component | Measured Result (4× NVIDIA L4, TP4, P2P off) | Implementation | Proof & Caveats |
|---|---|---|---|
| **SGLang QSA Pair-Split DCP2 + Two-State Compact Mamba** | Virtual KV pool **+58.5%** (`650,880 → 1,031,488` tokens; `515,744` physical rows/rank; `1,045 MiB` free/GPU post-graph). | [`sglang_harness/pair_split/`](sglang_harness/pair_split/) · [`sglang_harness/compact_mamba/`](sglang_harness/compact_mamba/) · [`compact_memory_speed_l4x4.json`](sglang_harness/profiles/compact_memory_speed_l4x4.json) | [`sglang_harness/docs/RESULTS.md`](sglang_harness/docs/RESULTS.md) · [`ARCHITECTURE.md`](sglang_harness/docs/ARCHITECTURE.md). Opt-in candidate while short MTP2 decode accuracy gate remains open; production stays on saved baseline (`production_l4x4.json`). |
| **Combined Compact + Native FP8 Matched 600s Replay** | Decode throughput **+10.87%** at 24w (`373.44 → 414.05` gen tok/s; `578.56` prefill tok/s) and **+4.13%** at 32w (`435.16 → 453.11` gen tok/s; `662.40` prefill tok/s); `0` errors, `0` retractions, `166.6K–172.5K` effective host hits. | [`sglang_harness/driver/vendor/replay_sglang.py`](sglang_harness/driver/vendor/replay_sglang.py) · [`int3_source/`](sglang_harness/driver/vendor/int3_source/) · [`draft_selection.py`](sglang_harness/driver/vendor/draft_selection.py) | [`sglang_harness/docs/RESULTS.md`](sglang_harness/docs/RESULTS.md) · [`MEMORY_SPEED_PORT.md`](sglang_harness/docs/MEMORY_SPEED_PORT.md). Measured on source `a90a0e1` with matched 104-history corpus; later concurrency-lock repair (`c79ec4d`) passed all 24 forced-state paths but was not re-benchmarked. |
| **Ada SM89 Native FP8 PTX Conversion (`cvt.rn.f16x2.e4m3x2`)** | Isolated `_dcp_sparse_attention` cold-cache median **-65.6%** at 72 rows (`1.017 → 0.350 ms`, **2.90×**), **-64.8%** at 96 rows (`1.018 → 0.359 ms`, **2.84×**), **-63.0%** at 2,048 rows (`18.320 → 6.788 ms`, **2.70×**); registers `221 → 158` (`0` spills); all `256` E4M3 codes & **`5,632`** cold target log-probs (22 cases × 2) bit-exact. | [`sglang_harness/driver/vendor/qsa_native_fp8_conversion.py`](sglang_harness/driver/vendor/qsa_native_fp8_conversion.py) · [`apply_qsa_native_fp8_conversion.py`](sglang_harness/driver/vendor/apply_qsa_native_fp8_conversion.py) · [`test_qsa_native_fp8_conversion.py`](sglang_harness/driver/tests/test_qsa_native_fp8_conversion.py) | [`sglang_harness/docs/RESULTS.md#ada-sm89-native-fp8-ptx-microbenchmark--decode-cycle-profile`](sglang_harness/docs/RESULTS.md#ada-sm89-native-fp8-ptx-microbenchmark--decode-cycle-profile) · [`KNOWN_ISSUES.md`](sglang_harness/docs/KNOWN_ISSUES.md). Gated opt-in (`SGLANG_QSA_NATIVE_FP8_CONVERSION=1`, SM89 only); live shadow assessor lacked per-graph buffer identity and reported `MISMATCH`, so decode equivalence remains open. |
| **vLLM 3-Stage Hybrid KV & Recurrent Offload** | Verified across **4× L4 (TP4, MTP off)**: **512/512** exact output IDs & **16/16** exact log-probs after reload; **1,220/1,220** logical-owner cache pages bit-exact across 4 ranks; `600 s` async replays at 12/20/24w with `0` errors (`310.96` gen tok/s at 24w); fixed recurrent stride (`458,752 → 2,924,544 B`) & host capacity bugs. | [`vllm_kv_offload/src/01_rebased_port.patch`](vllm_kv_offload/src/01_rebased_port.patch) · [`02_reload_stride.patch`](vllm_kv_offload/src/02_reload_stride.patch) · [`03_host_capacity.patch`](vllm_kv_offload/src/03_host_capacity.patch) · [`install.py`](vllm_kv_offload/src/install.py) | [`vllm_kv_offload/evidence/SUMMARY.md`](vllm_kv_offload/evidence/SUMMARY.md) · [`REVIEW.md`](vllm_kv_offload/REVIEW.md) · [`INTEGRATION.md`](vllm_kv_offload/INTEGRATION.md). **MTP off only** — MTP2 speculative reload remains in progress (earlier 12-history MTP2 reload failed parity). |

---

## Architecture Highlights

### 1. SGLang Serving Stack ([`sglang_harness/`](sglang_harness/))
- **QSA Pair-Split DCP2 ([`pair_split/`](sglang_harness/pair_split/)):** Under TP4 with 2 global KV heads, naive replication wastes half of GPU KV memory. Pair-split DCP shards raw virtual slots by parity (`slot s → rank s % 2, physical row s // 2`) and compressed indexer groups by 4-slot parity (`group g → rank g % 2`), exchanging partial attention outputs + log-sum-exp across rank pairs while translating virtual↔physical rows transparently for HiCache host backup/restore.
- **Two-State Compact Mamba ([`compact_mamba/`](sglang_harness/compact_mamba/)):** Cuts GPU recurrent-state reservations from 128+ slots down to 64 slots for 32 concurrent requests (one private running slot + one lazy tracking buffer) by copying device prefixes into private slots before lock release, restoring HiCache host checkpoints directly into private slots, and queuing concurrent load-lock records per host checkpoint.
- **Ada SM89 Native FP8 PTX ([`qsa_native_fp8_conversion.py`](sglang_harness/driver/vendor/qsa_native_fp8_conversion.py)):** Replaces bitwise integer FP8 E4M3 unpacking inside the Triton `_dcp_sparse_attention` kernel with Ada's native `cvt.rn.f16x2.e4m3x2` inline PTX instruction + exact signed canonical NaN bit restoration (`0x7fc0`), cutting register pressure (`221 → 158`) and slashing isolated sparse-attention latency by ~65% while keeping `num_stages=2`.
- **Memory & Throughput Overlays ([`driver/vendor/`](sglang_harness/driver/vendor/)):** Persistent aliased INT3 MoE scratch workspaces with 512-row prefill chunking, TP4 local top-1 draft selection (avoiding full-vocab draft all-gathers) with extend-before-head row selection, shared pinned host token embeddings, byte-budgeted cgroup-aware HiCache sizing, and draft compressed-key host backup.

### 2. vLLM Native Hybrid KV Offload ([`vllm_kv_offload/`](vllm_kv_offload/))
- Extends vLLM's native `OffloadingConnector` via three clean, independently testable patch stages (`01_rebased_port.patch`, `02_reload_stride.patch`, `03_host_capacity.patch`) rather than maintaining a forked serving engine.
- Root-caused and fixed two subtle multi-group offload defects discovered via an independent logical-owner byte comparator across all 4 TP ranks:
  1. **Recurrent reload stride mismatch:** Computing source offsets from a `458,752 B` width instead of the actual `2,924,544 B` row stride silently stored and reloaded wrong recurrent state while self-consistent round-trip checks appeared to pass.
  2. **Host capacity under-accounting:** Flattening per-layer groups before sizing allowed the scheduler to address host slot `657` against a worker allocation of `0..646`.

---

## Quick Start: Run All CPU Test Suites

All unit, installer, patch-idempotency, stride/capacity, and PTX/capability-gating
tests run cleanly on CPU with **no GPU, model weights, or private data required**:

```bash
# 1. Install minimal CPU test dependencies
python3 -m pip install -r vllm_kv_offload/requirements-cpu.txt -r sglang_harness/requirements-cpu.txt

# 2. vLLM KV offload suite (30 tests)
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider vllm_kv_offload/tests

# 3. SGLang pair-split DCP2, compact Mamba, and driver/FP8-PTX suites
for suite in pair_split/tests compact_mamba/tests driver/tests; do
  PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider \
    --import-mode=importlib -o "pythonpath=sglang_harness" \
    "sglang_harness/$suite" || exit 1
done
```

Tests that optionally validate against an external sealed phase-2 runtime
tarball skip gracefully unless `SGLANG_PHASE2_ARCHIVE` is exported.

---

## Repository Structure

```text
arc-agi-2-inference/
├── sglang_harness/
│   ├── pair_split/           # QSA pair-split DCP2 patchset, installer & CPU tests
│   ├── compact_mamba/        # Two-state compact Mamba patchset, installer & CPU tests
│   ├── driver/
│   │   ├── host_driver.py    # Linux host deployment, replay & correctness orchestration
│   │   ├── vendor/           # Ada SM89 FP8 PTX, INT3 MoE workspaces, draft selection, HiCache budget, replay/correctness clients
│   │   └── tests/            # CPU unit & patch-idempotency test suite (incl. FP8 PTX checks)
│   ├── profiles/             # Saved 4× L4 server launch profiles (baseline & opt-in compact)
│   └── docs/                 # ARCHITECTURE.md, RESULTS.md, MEMORY_SPEED_PORT.md, KNOWN_ISSUES.md
├── vllm_kv_offload/
│   ├── src/                  # 3-stage patches (01..03), install.py, base/final/context snapshots
│   ├── tests/                # 30 CPU regression tests
│   ├── evidence/             # SUMMARY.md & redacted 4× L4 proof JSON receipts
│   ├── scripts/              # Stdlib-only cgroup/RSS memory watcher & offline scanner
│   └── README.md / INTEGRATION.md / REVIEW.md
└── LICENSE                   # MIT
```

## Team & Attribution

Built during **ARC Prize 2026 (ARC-AGI-2)** by **Seth Moudry** (Silver Medal,
`55 / 3,543`, Top `1.6%`; reached Top 10 independently before teaming with
Kaggle Grandmasters `khahuras` and `Chris Deotte`). All code in this
repository is Seth Moudry's authored inference/systems engineering work, built
as additive patchsets and overlays on top of upstream SGLang and vLLM.
Licensed under the [MIT License](LICENSE).
