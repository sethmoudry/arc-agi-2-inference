# Integration guide

Use your complete serving repository. This folder contains a reference subset.
It does not contain a server distribution, model, compiler output, or task data.

## 1. Compare the base

Read README.md and evidence/base_identity.json. The upstream base commit is
`e9757321527ca1ecd514c07c1418dd2c53da3d19`.
The version is `0.29.1rc1.dev573+ge97573215`.
The tested Python runtime has custom changes on that base.
Check the Python environment used by your worker processes, not only your shell.

```bash
git -C "$VLLM_ROOT" rev-parse HEAD
python -c 'import importlib.metadata as m; print(m.version("vllm"))'
python -c 'import importlib.util as u; print(u.find_spec("vllm").origin)'
python src/install.py --root "$VLLM_ROOT" --report install_check.json
```

`VLLM_ROOT` is the directory that contains `vllm/`.
The default installer uses a small temporary source copy.
It writes no changes to your checkout. It needs Git and Python 3.12 or later.
Review every warning and the JSON report. The command returns zero after warnings.
It does not certify a usable installation or stop a server.

Compare your native connector, hybrid cache groups, recurrent prefix retention,
Mamba snapshot buffers, asynchronous output hooks, and worker acknowledgements.
The input already uses `gdn_final_state_cache.py` and `exp317_prefix_trace.py`.
Their reference source is in `src/context/`. They are not separate installer stages.
On a different stack, port the required behavior into your existing hooks.
Keep model-specific sparse-attention and embedding-table support in your serving tree.

## 2. Apply the stages in order

Save your current checkout with your normal source-control workflow.
Stop your own server before editing files that it imports.

```bash
python src/install.py --root "$VLLM_ROOT" --apply --report install_result.json
```

The sequence is fixed:

1. `01_rebased_port.patch`: packed per-group native transfers and completed recurrent snapshots.
2. `02_reload_stride.patch`: actual recurrent block stride and overlap checks within each cache group.
3. `03_host_capacity.patch`: full per-layer group size before scheduler flattening.

A conflict prints a warning and leaves that stage for manual merging.
The installer continues to report the remaining stages.
A partial result is work to review. Do not label it an integration pass.
Use the patch hunks, `src/base/`, and `src/final/` to finish the merge.
Do not replace your full source tree with this subset.
Rebuild or install your vLLM tree with its normal workflow.
Restart all worker processes so that they register fresh cache views.

The installer does not add a version, hash, device-count, or memory gate to inference.
The archived runtime source retains its original validation code.
Do not convert every original exception to a warning mechanically.
An unsupported cache view needs a valid fallback to ordinary prefix miss and re-prefill.
Continuing a copy with guessed addresses can corrupt the restored state.

### Files changed

All paths below start below `vllm/`. `src/source_map.json` has full paths and original hashes.

| Stage | Paths |
|---|---|
| Rebased port, 13 files | `distributed/kv_transfer/kv_connector/v1/offloading/{config,scheduler,worker}.py`; `v1/core/sched/scheduler.py`; `v1/core/single_type_kv_cache_manager.py`; `v1/core/{spec_reply_checkpoint,spec_reply_offload}.py`; `v1/kv_offload/base.py`; `v1/kv_offload/cpu/gpu_worker.py`; `v1/worker/gpu/{async_utils,model_runner}.py`; `v1/worker/{mamba_utils,spec_reply_checkpoint}.py`. |
| Reload fix, 1 file | `distributed/kv_transfer/kv_connector/v1/offloading/worker.py`. |
| Capacity fix, 2 files | `v1/core/kv_cache_utils.py`; `distributed/kv_transfer/kv_connector/v1/offloading/config.py`. |

These stages touch 14 distinct files. Three modules are new in the base subset.
The final worker file remains byte-identical to the proven reload worker:
`1de1186064c6c4e04da6bafaf007d26d9bd970618f7bb9f7cc915352a5790385`.
REDACTIONS.json records public reference removals in six other snapshot files.
Those removals affect comments and diagnostic text. They do not change calculations.
The patches retain the original runtime changes. Stage hashes record original source;
snapshot hashes describe the packaged reference copies.

## 3. Enable the port

Keep the runtime environment names below. Existing source uses those names.
MTP is off when the server has no speculative decoding configuration.
Do not pass a speculative configuration for the first check.

```bash
export EXP478_SPEC_REPLY_CHECKPOINT=1
export EXP515_PACKED_NATIVE_OFFLOAD=1
export EXP317_REPLY_END_PREFIX_CACHE=1
export EXP292_GDN_FINAL_STATE_CACHE=1
export EXP429_REPLY_BOUNDARY_HOLD=1
export EXP429_RETAIN_896_BOUNDARY=1
export VLLM_USE_SIMPLE_KV_OFFLOAD=0
export EXP515_ACCEPTED_TOKEN_OFFLOAD=0
export EXP502_OFFLOAD_TRACE=1
export EXP502_OFFLOAD_TRACE_PATH="$PWD/offload_trace.jsonl"
```

For the proven TP4 sparse-attention path, use `VLLM_EXP275_QSA_PAIR_SPLIT=1`.
This is a custom model setting. Do not assume it works for another topology.
The tested stack used the multiprocessing executor, prefix caching, chunked prefill,
asynchronous scheduling, a 128-token configured block size, and these prefix options:

```text
--tensor-parallel-size 4
--distributed-executor-backend mp
--enable-prefix-caching
--enable-chunked-prefill
--async-scheduling
--block-size 128
--prefix-cache-retention-interval 896
--prefix-match-unit 32
--kv-offloading-backend native
--kv-offloading-size 8
```

Add these options to your normal model server command after you merge the source.
The example pool is 8 GiB total. It is a small starting value, not a measured optimum.
Keep your model, cache dtype, quantization, and graph settings explicit in the test receipt.
The proof used INT3 experts, an FP8 attention/index cache, and BF16 recurrent state.
Its 24-worker graph sizes were `[1, 2, 4, 8, 12, 16, 20, 24]`.
The cache groups have their own physical page spans. Do not infer their spans from 128 alone.

`EXP478_SPEC_REPLY_CHECKPOINT` enables completed recurrent checkpoints.
`EXP515_PACKED_NATIVE_OFFLOAD` enables the packed per-group path.
`EXP317_REPLY_END_PREFIX_CACHE` and the recurrent retention settings are custom base prerequisites.
`VLLM_USE_SIMPLE_KV_OFFLOAD=0` selects the native `OffloadingConnector` path.
`EXP515_ACCEPTED_TOKEN_OFFLOAD` is an older MTP prototype. Keep it at zero.
The tested no-MTP path does not need it. The package includes no MTP2 repair.
`EXP502_OFFLOAD_TRACE` defaults to zero. When it is one, set a writable trace path.
The trace can grow. Include its file cache in the host memory budget.
Turn tracing off after validation if you do not need it.

### Disable the port

Remove `--kv-offloading-size` and `--kv-offloading-backend` from the command.
Set `EXP478_SPEC_REPLY_CHECKPOINT=0`, `EXP515_PACKED_NATIVE_OFFLOAD=0`, and
`EXP502_OFFLOAD_TRACE=0`. Remove `EXP502_OFFLOAD_TRACE_PATH`.
Keep `EXP515_ACCEPTED_TOKEN_OFFLOAD=0`.
Restart the server. Its other intentional prefix-cache settings can stay enabled.
Disabling runtime flags does not undo source files. Use your saved checkout to undo the port.

## Host cache limit

The host KV pool is already bounded. It is one fixed allocation per engine.
The CUDA path maps one shared `/dev/shm` region across the ranks.
Each rank takes its own area in each row for this tested layout.
The workers pin that region for direct transfers when vLLM's `PIN_MEMORY` is enabled.
The fallback tensor path also uses a fixed number of rows.
The byte setting bounds payload capacity. Process metadata and transfer buffers need extra RAM.

| Setting or behavior | Source evidence in this package |
|---|---|
| CLI default is unset; native is the default backend | `src/configuration_reference.txt`, excerpt of `vllm/config/cache.py:256-265`. |
| GiB is converted to bytes | Same reference, `vllm/config/vllm.py:1095`: `{"cpu_bytes_to_use": kv_offloading_size * (1 << 30)}`. |
| One budget covers all ranks | `src/final/vllm/v1/kv_offload/cpu/spec.py:105-120`: multiply worker bytes by `world_size`, then divide the total byte budget by the aligned chunk width. |
| Fixed number of rows | `cpu/spec.py:120`: `self.num_chunks = int(cpu_bytes_to_use) // aligned_kv_bytes_per_chunk`. |
| Fixed shared allocation | `cpu/shared_offload_region.py:108`: `self.total_size_bytes = self.num_chunks * self._row_stride`; line 141 calls `os.ftruncate(self.fd, self.total_size_bytes)`; line 148 maps that size. |
| Pinning and fallback | `cpu/gpu_worker.py:885-889` calls `pin_mmap_region`; lines 962-967 allocate `(num_cpu_chunks, cpu_page_size_bytes)` in the tensor path. |
| Default eviction | `cpu/spec.py:135`: `self.extra_config.get("eviction_policy", "lru")`. |
| Full pool | `cpu/manager.py:303-327` requests idle entries, protects current input keys, and returns `None` when enough slots cannot be freed. `cpu/policies/lru.py:115-155` selects the oldest eligible entries. |

The table's `cpu/` paths continue below `src/final/vllm/v1/kv_offload/`.
LRU means least recently used. It drops host copies of idle cache chunks.
It cannot evict chunks pinned by an active transfer or protected by the current store.
If it cannot get enough space, it skips the new store. It does not expand the pool.
A later cache miss recomputes the missing prefix if no usable copy remains elsewhere.
The RAM remains allocated after eviction. Change the size through a server restart.
The existing policy does not print a warning for each eviction.
There is no added cap or eviction logger because the required fixed limit already exists.

Use this rule in bytes. Count shared memory once.

```text
host_cache_bytes = memory_limit
                 - (weights/PLE/pinned tables
                    + measured peak of the rest of the server and the solver
                    + fixed reserve)
```

PLE means the model embedding tables held in host RAM.
Use the smallest finite limit from host RAM and all visible parent cgroups.
A cgroup is an operating-system limit for a process group.
Allow space for page alignment, process metadata, transfer buffers, and `/dev/shm` users.
Treat a nonpositive budget as a warning to use ordinary inference without host offload.
Do not estimate the budget from host MemAvailable alone on a container system.

The supplied Kaggle example has a 173 GiB cgroup limit and about 52 GB pinned PLE.
One run reached only 738 MiB free after about 25 minutes.
Use a fixed reserve of at least 12-16 GiB. Use more when the peak is uncertain.
A 28 GiB reserve is a conservative example, not a measured requirement for every stack.
Start with about 2 GiB per rank. On TP4, set about 8 GiB total.
Raise it only after a long representative run has a flat memory curve and enough reserve.
The archive's 48 GiB pool was a test setting on another memory envelope.
It is not a portable recommendation for a 173 GiB container.

File cache from weight reads and logs counts toward `memory.current` on cgroup systems.
Shared `/dev/shm` pages also count. `memory.stat`'s `file` value includes `shmem`.
Do not add the two values when you calculate total use.
Process RSS values can count the same shared pages in several ranks.
Use cgroup usage for the whole group and process RSS to find where use grows.

After the model has loaded, you can advise the kernel to release clean file-cache pages.
POSIX_FADV_DONTNEED is a file-cache hint. It does not unpin live tables or guarantee release.
Apply it only to weight files whose load is complete. Keep a separate measured reserve.
A memory-mapped page can be read again later.
The following helper only prints a warning if the platform cannot use the hint:

```python
import os

def release_clean_weight_cache(weight_path):
    try:
        with open(weight_path, "rb") as handle:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError) as error:
        print("WARNING: file-cache hint unavailable:", type(error).__name__)
```

### Per-minute memory line

```bash
python scripts/host_memory_watch.py --root-pid "$SERVER_PID" --interval 60 >> host_memory.jsonl
```

Use `--once` for one sample. Run another monitor for a separate solver process tree.
The monitor reads cgroup v2 `memory.current`, `memory.max`, `memory.stat`
(`anon`, `file`, `shmem`), `memory.events`, and each process's RSS.
It reports visible ancestor cgroups too. It prints US Eastern time with its zone.
It prints warnings if Linux files are missing. It never stops the server.
It does not print command lines, machine names, account paths, or mapped file names.
Watch growth in anon and shmem, growth or reclaim in file, and changes in
`memory.events` such as `high`, `max`, `oom`, and `oom_kill`.
Keep monitoring past the earlier 25-minute failure point and through the longest workload.

## 4. Known failure modes and their fixes

1. **Wrong recurrent stride.** Stride is the byte distance between physical rows.
   The old code used a padded width of 458,752 bytes. The TP4 layout used 2,924,544.
   Stage 2 selects `ref.stride(0) * ref.element_size()` for recurrent packed views.
   Measure actual strides on your stack. Do not hard-code those TP4 numbers.
   A store/load round trip can still pass when the store chose the wrong source.
   Compare the independently located logical owner as well.
2. **Overlapping groups.** Different cache groups can reuse one allocation.
   Stage 2 checks overlap within each selected group. A combined global overlap
   test can reject valid group reuse. Preserve real storage offsets and row strides.
3. **Wrong host slot range.** The scheduler once chose slot 657 while the worker
   had only slots 0-646. Stage 3 saves the full per-layer byte aggregate before
   scheduler flattening. Scheduler and worker must calculate the same capacity.
   Resizing only the worker or hiding the bounds error does not fix the mismatch.
4. **Incomplete or rejected state.** Store completed accepted recurrent snapshots.
   Keep their source blocks alive until all worker transfers complete.
   Exclude the mutable draft tail before whole-page storage. Do not drop another
   full page at lookup after the stored page is already committed.
5. **Draft-state completion with MTP2.** The ordinary output-copy event can occur
   before draft proposal writes finish. It cannot prove completed draft KV.
   A draft row also depends on the accepted next token at the boundary.
   Changed next tokens, image identity, or cache salt must not reuse stale state.
   The no-MTP proof does not settle these requirements. The MTP2 repair is in progress.
   No activation bank or draft replay implementation is installed by this package.

## 5. CPU verification

From this extracted folder:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests
```

The 30 tests cover installation and repeat installation, conflict warnings,
recurrent source addresses at a nonzero block, per-group overlap, scheduler/worker
capacity equality, flag-off behavior, accepted checkpoint rules, committed tail
storage, fixed host slot reuse, LRU protection, and memory-monitor fixtures.
They execute selected real source functions with small stubs.
They do not import CUDA, torch, or a model.
They do not exercise real DMA, GPU scheduling, or distributed completion.
DMA means a direct memory transfer between devices.

The tests read `src/final/`. Port the equivalent tests to the source you merged.
Use your normal vLLM checks too. Compare flags-off inference with your old server.

## 6. Short GPU check recipe for the receiving agent

This is a recipe for your stack. This handoff did not allocate a GPU.
Teacher forcing means scoring the same fixed token sequence in both paths.
A log probability is the logarithm of a token's probability.

1. Freeze small histories from your own allowed data. Keep literal token IDs,
   images, image order, positions, cache salt, a common checkpoint B, and suffix.
   Use MTP off. Record the actual GPUs, rank count, code, flags, and group layouts.
2. Run repeated cold and GPU-resident controls. Score the fixed suffix in both.
   Establish whether each control repeats exactly on that stack.
3. Warm all required groups. Record completed host stores. Evict the chosen GPU
   prefixes while preserving the host pool. An idle GPU-only prefix reset is a
   diagnostic option if your stack has it. Do not use a reset that clears host data.
4. Prove the restored span has no usable GPU keys before reload. The optional
   trace records `gpu_hash_registered`, `gpu_hash_evicted`, `store_complete`,
   `load_queued`, and `load_complete`. Match each load to its request and boundary.
   Check the worker log's `submitted` and `finished` job records on every rank.
   Check all required attention, index, and recurrent groups. A cache flag or an
   attention-only hit is insufficient proof.
5. Score the same fixed suffix after host reload. Compare token log-probability
   bits with the exact resident control. Keep top-token scores as extra evidence.
   If the resident control varies, mark the exact check inconclusive.
   Do not widen a tolerance after seeing the reload result.
6. Briefly compare logical source bytes, store source bytes, host bytes, and restored
   bytes at nonzero physical blocks. Record event order and source lifetime.
   Raw sparse-attention ring omission needs a separate dependency check for your model.
   Do not assume the TP4 ring result transfers to TP1 or another GPU layout.
7. Repeat without diagnostic copy synchronization. Then run a long asynchronous
   pressure workload with the memory monitor. Record completed host hits, re-prefill
   tokens, errors, throughput, and memory growth. Separate explicit-reset proof from
   natural eviction proof. Keep MTP2 and six-A100 readiness open until tested.
