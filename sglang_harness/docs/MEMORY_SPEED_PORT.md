# Memory and speed switches

These switches are experimental. They do not select a production profile.
The combined GPU check is pending.

Apply the phase-2 and compact-state installers first. Apply the following
late installers after them. Each late installer takes the installed source
directory. Run the installers before the server starts.

| Feature | Switch or option | Late installer |
|---|---|---|
| Compact recurrent state | `SGLANG_MAMBA_COMPACT_STATE=1`; 64 GPU state slots; 32 running requests | `apply_compact_diagnostics_patch.py --runtime-root <site-packages>` |
| Draft local top-1 | `SGLANG_DRAFT_LOCAL_TOP1=1` | `apply_draft_selection_patch.py --runtime-root <site-packages>` |
| Select accepted draft rows before the head | `SGLANG_DRAFT_EXTEND_SELECT_BEFORE_HEAD=1` | Same draft installer. |
| Shared INT3 projection scratch | `SGLANG_INT3_ALIAS_PARTIALS=1` | Copy the packaged `int3_source/moe.py` and `workspace.py` into `sglang_int3`. |
| Internal 512-row INT3 prefill | `SGLANG_INT3_PREFILL_CHUNK_512=1` | Same source copy. Keep `SGLANG_INT3_PERSISTENT_WORKSPACE=1`. |
| Host cache budget in bytes | `SGLANG_HICACHE_BYTES_PER_RANK=auto`; `SGLANG_HICACHE_MAMBA_SLOTS=128` | `apply_host_cache_bytes_patch.py --runtime-root <site-packages>` |
| Normal token embedding on the host | `SGLANG_HOST_TOKEN_EMBEDDING=1`; keep `SGLANG_DRAFT_SHARED_DENSE=1` | `apply_host_embedding_patch.py --runtime-root <site-packages>` |
| Prefill cadence | `--prefill-decode-interval 2` | `apply_int3_memory_speed_patch.py --target <site-packages>/sglang/srt/managers/scheduler.py` |

Each active feature prints `SGLANG_FEATURE` at startup. It prints
`SGLANG_COUNTER` once per minute. The cadence counter measures actual deferred
prefill decisions. The compact counter includes host-restore requests.
The host budget counter reports the selected byte budget.

The byte budget uses one memory snapshot from rank zero after model load.
It reserves 15 GiB for the node and another 256 MiB per rank for pool overhead.
A numeric byte request cannot exceed this budget. The checkpoint setting
requests 128 checkpoints plus one padding slot. The current host allocator
exposes the padding slot too. The allocation receipt reports tensor sizes
and exposed slot bookkeeping. It does not measure allocator overhead.
If budget selection fails, the code warns and uses the existing policy.
Keep the existing automatic host budget enabled for this fallback.

The INT3 scratch views share one backing allocation. Layer calls must use
the same CUDA stream. Each chunk output copy must complete in stream order
before the next chunk overwrites the scratch. A tail of fewer than 12 rows
uses the routed native kernel. The GPU check must compare that case too.

Draft local top-1 uses the unchanged rank-local head. It exchanges one score
and token ID per rank and resolves ties by the lowest global token ID.
The first implementation uses the plain TP4 greedy decode path. Other draft
paths retain full logits. Accepted-row selection keeps full hidden-state
capture and selects only the head rows.

The host embedding uses the existing mapped-host BF16 gather. The target and
draft share one host Parameter. The output head stays on the GPU.
The native storage diagnostic is optional. Set
`SGLANG_INT3_STORAGE_DIAGNOSTIC=1` after applying its late installer to compare
scratch layouts and 512-row tails before KV sizing.

Do not infer a capacity or throughput gain from these CPU checks.
