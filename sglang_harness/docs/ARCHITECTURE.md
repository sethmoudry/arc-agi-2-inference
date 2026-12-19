# Architecture

## Components

This public release contains the curated SGLang inference optimization modules,
host driver/replay/correctness tooling, and server launch profiles developed for
4× NVIDIA L4 serving (TP4, EP4, PP1, DCP2, MTP2, FP8 KV cache, HiCache).
Private competition solver bundles, model weights, and third-party model/loader
files are intentionally excluded.

- `pair_split/` implements QSA (Qwen Sparse Attention) pair-split Decode Context
  Parallelism (DCP2) across paired TP4 ranks, splitting both main KV cache pages
  and the compressed indexer cache, with an exact-hash installer and CPU test suite.
- `compact_mamba/` composes on top of `pair_split/` to implement two-state
  compact Mamba recurrent-state allocation (64 GPU slots for 32 running requests)
  and direct HiCache host-checkpoint restoration, with its own installer and CPU
  test suite.
- `driver/vendor/` contains opt-in late runtime overlays and host tooling:
  Ada SM89 native FP8 E4M3 PTX conversion (`qsa_native_fp8_conversion.py`),
  INT3 routed MoE persistent workspace aliasing and 512-row prefill chunking
  (`int3_source/`), TP4 local top-1 draft selection and extend-before-head
  (`draft_selection.py`), shared pinned host token embeddings
  (`host_token_embedding_helper.py`), byte-budgeted HiCache allocation,
  and matched 600-second replay and fixed-score correctness clients
  (`replay_sglang.py`, `correctness_sglang.py`).
- `profiles/` records the saved four-L4 baseline (`production_l4x4.json`),
  Kaggle phase-2 (`kaggle_phase2_free090.json`), and opt-in combined compact
  candidate (`compact_memory_speed_l4x4.json`) server launch configurations.

The base serving runtime is a pinned SGLang release (Pennyroyal v2.5.3) with
target INT3 weight support and FP8 KV caching. The INT3 overlay adds persistent
workspaces, loader compatibility, and the target model's INT3 weight path. The
host driver installs and controls the serving stack on Linux hosts and includes
replay and score-check clients.

The runtime patch manifest uses the `sglang-runtime-patches-v1` schema. The runtime upgrade receipt uses the `sglang-kernel-v3-upgrade-v1` schema.

The patch set changes Qwen4-Exp QSA cache allocation, writes, sparse selection, attention, graph metadata, and HiCache transfers. The production installer restores the recorded source and applies the requested feature patches. Optional patch errors print `WARN` and let the server continue. Each feature switch defaults off.

TP means tensor parallelism. EP means expert parallelism. PP means pipeline parallelism. DP means data parallelism. KV means key and value. INT3 and INT4 mean three-bit and four-bit weight formats. FP8 means an eight-bit floating-point cache format. LSE means log-sum-exp, the normalization value used to merge partial attention outputs. SHA-256 is the Secure Hash Algorithm with a 256-bit digest. These terms describe the settings below.

HiCache moves unused cache pages to host memory. The target main cache and compressed cache use logical virtual slots. The host pool translates those slots to local physical rows when it backs up or restores pages.

## QSA pair split

TP4 places each of the two key and value heads on two ranks. The split assigns each virtual raw token slot to one rank. Each rank stores half of each replicated QSA head. A virtual page has 64 slots and maps to a physical page with 32 rows. Rank `r` owns slot `s` when `s % 2 == r`. Its physical row is `s // 2`. Slot ownership does not use rotary positions, so image position axes do not change ownership.

Phase 1 splits the main key and value cache. Each rank gathers query heads, runs attention over its local cache rows, and returns partial output with log-sum-exp values. A two-rank collective merges the results. The existing indexer and compressed cache remain replicated in phase 1.

Phase 2 also splits the compressed indexer cache. Four raw slots form one compressed group. Group `g` belongs to rank `g % 2`; local physical row is `g // 2`. A local GPU scorer reads local compressed keys. Each rank keeps 512 candidates. The ranks gather candidates and choose the same stable top-k. Invalid candidates use `-1`.

The fused compressor does not mask negative locations. The patch sends peer and dummy writes to row zero in a reserved page. Visible pages start at virtual raw slot 64, which maps to physical compressed row eight. The scorer does not select the reserved row.

The phase-2 installer applies to the exact supported runtime base. It checks pinned dependencies, applies file patches, and verifies resulting hashes. Roll back this patch before applying a different revision. Keep its receipt and backups until rollback is no longer needed.

The optional `compact_mamba/install.py` composes phase 2 with the two-state
Mamba policy. It checks both stages before it changes source files. It verifies
the final hashes of shared files and rolls both stages back in reverse order.
See [the compact-state guide](../compact_mamba/README.md) for later-overlay
ordering and the GPU test plan.

## Memory budget per GPU

Production defaults retain the saved baseline while the short decode accuracy gate is open. The following values describe the combined candidate.

The opt-in `compact_memory_speed_l4x4.json` candidate uses four L4 GPUs, TP4, EP4, PP1, and the existing FP8 cache format. It uses memory fraction 0.973 and 64 GPU Mamba slots for 32 requests. It has 1,031,488 virtual KV tokens and 515,744 physical main-cache rows per rank. Each GPU had 1,045 MiB free after graph capture. Full decode graphs cover batches 1, 8, 16, 24, and 32.

The target and draft share a pinned host token table. Their output head stays on the GPU. Draft token selection exchanges the local maximum and token ID. Ties select the smallest global token ID. Draft extend selects rows before the output head. INT3 projections share their scratch buffer and use internal 512-row prompt chunks.

The host cache budget uses bytes. The measured boot selected 30,423,710,720 bytes per rank and 256 usable Mamba checkpoint slots. The byte budget can change with available cgroup memory. The scheduler uses `--prefill-decode-interval 4`. The frozen scheduler does not consume `num_continuous_decode_steps`. P2P and custom all-reduce stay disabled.

The following memory breakdown describes the earlier rejected profile at memory fraction 0.98.

The per-GPU measurements from the 2026-10-28 profile are:

| Memory use | Measurement | Condition |
|---|---:|---|
| Target weights | 14.18 GB | INT3 target, four L4 GPUs, TP4 and EP4. |
| Draft weights | 0.41 GiB | INT4 draft with shared embedding and output head. |
| Persistent INT3 workspace | 351,369,700 bytes | Target worker, 32 requests, maximum chunk 2,048 tokens. |
| Captured graphs | About 0.88 GiB | Sum for decode batch sizes 1, 8, 16, 24, and 32. |
| Mamba state, convolution, and intermediate state | 1.70 GB + 0.07 GB + 0.03 GB | Earlier four-L4 profile, 128 cache slots. This historical profile kept 128 slots. The current profile uses 64 slots. |
| Free memory after graph capture | 765 MiB | Phase 2, memory fraction 0.98. |

The phase-2 prefill probe used 455,379,968 bytes. The separate indexer scorer probe used 325,349,376 bytes. Backend allocation used 444,991,488 bytes. The pre-KV reserve is 1,319 MiB per GPU, including a 150 MiB margin. This reserve sums separate measurements. It is an estimate, not a measured full-context peak.

With the supported FP8 MTP profile, the phase-2 variable cache cost is 4,032 bytes per virtual token per rank. It excludes fixed model state, graph memory, allocator rounding, and temporary scorer and communication buffers. Measure capacity on the target host. Do not derive it from this byte count alone.

## Limits of the split

The split requires TP4, PP1, DP1, two global KV heads, and the supported indexer geometry. The run uses DCP size 2, the `a2a` backend, and page size 32. Draft caches and the raw compression ring stay replicated. The patch does not split query heads or recurrent state.
