# Compact Mamba state

Use `SGLANG_MAMBA_COMPACT_STATE=1` to target two Mamba state slots per running
request. The default is off. Use 64 slots for 32 running requests in the first
GPU test. Keep QSA phase 2, HiCache, MTP2, overlap scheduling, BF16 states, and
the current 64-token tracking interval.

A checkpoint stores the recurrent state at a reusable prefix boundary. The
base admission ratio reserves three slots plus one for lazy tracking with
overlap. The existing skip-decode-lock option reduces this ratio to three.
The compact policy uses one running state and one tracking buffer. It can
skip an intermediate checkpoint when the pool is full.

The policy copies a device prefix into a private running slot before it
releases the source lock. It uses the existing in-place lazy tracking guards
for normal and speculative boundaries. HiCache restores a host checkpoint
directly into the private running slot. It keeps the immutable host copy.
An active host load temporarily excludes its source node and ancestors from
prefix matching. This avoids an eager copy before the host data arrives.
It can also cause a temporary miss on a completed ancestor.

The first build requires CUDA, resident write-through HiCache, lazy tracking,
overlap, and MTP with two draft steps, one branch, and three verify tokens.
It rejects INT8 checkpoints, held sessions, L3 storage, and disaggregation.
It does not implement a one-state mode.

## Source composition

`patch/manifest.json` pins the phase-2 pair-split manifest. The compact before
hashes for `server_args.py` and `kv_cache_configurator.py` equal the phase-2
after hashes. The compact patch adds its changes to those exact files. It
keeps the phase-2 QSA guards, sizing, and compressed cache split intact.

The other five existing files have their exact runtime before hashes. Six
unchanged dependencies remain pinned. The source fixtures under `tests/`
allow a full CPU install and rollback check with the real manifests.

The source points are:

- `kv_cache_configurator.py`: `_calculate_mamba_ratio` changes the admission
  divisor only when the switch is on.
- `schedule_batch.py`: the lazy decode and speculative preparation functions
  keep one tracking buffer and use the existing in-place fallback.
- `mamba_component.py`: prefix copy, pending-load checks, and direct host
  restore preserve ownership of each state slot.
- `schedule_policy.py` and `unified_radix_cache.py`: request locks keep main
  KV data protected after the private Mamba copy completes.
- `allocation.py`: slot pressure drains completed local host backups before
  cache eviction. It does not call a new collective.

## Install both patches

Use this installer for the next stopped-server test boundary. It applies
phase 2 first and compact Mamba second. It checks both stages before the first
write. It requires exact hashes and separate state directories for the two
receipts. It also accepts an existing phase-2 install with its valid receipt.
Keep both state directories until rollback is no longer needed.

Run from the checked-out `sglang_harness` folder. Replace the runtime path
with the `site` value in the driver's runtime configuration.

```sh
python3 compact_mamba/install.py apply \
  --runtime-root /workspace/sglang_harness/driver/installed/runtime/site-packages \
  --state-dir /workspace/sglang_harness/driver/receipts/compact_mamba \
  --pair-state-dir /workspace/sglang_harness/driver/receipts/pair_split
python3 compact_mamba/install.py verify \
  --runtime-root /workspace/sglang_harness/driver/installed/runtime/site-packages \
  --state-dir /workspace/sglang_harness/driver/receipts/compact_mamba \
  --pair-state-dir /workspace/sglang_harness/driver/receipts/pair_split
```

The combined verification checks final installed source hashes against this
checkout. It accounts for the two overlapping files. A standalone phase-2
verification cannot describe the final compact versions of those files.
Record the checkout commit, both manifest hashes, and the install receipt.
Do not modify a running GPU job or its installed source files.

The runtime must have a clean phase-2 composition before this installer runs.
The separate production and pre-KV profiling hooks can change
`model_runner.py` after phase 2. Reverse those later overlays with their own
recorded backups before changing this stack. Install and verify the combined
stack, then reapply the selected later hooks from the same checkout. Keep
their receipts and check their resulting hashes separately before boot.
The combined verifier rejects those later source changes until they are
reversed. It does not silently accept a different source composition.

To restore the exact runtime before both patches, stop the test server and run:

```sh
python3 compact_mamba/install.py rollback \
  --runtime-root /workspace/sglang_harness/driver/installed/runtime/site-packages \
  --state-dir /workspace/sglang_harness/driver/receipts/compact_mamba \
  --pair-state-dir /workspace/sglang_harness/driver/receipts/pair_split
```

This restores compact Mamba first, then phase 2. The installer checks the
complete rollback before it writes any file. It retains receipts if an
interrupted rollback needs recovery. Reverse any later production hooks first.

## CPU checks

From the repository root:

```sh
python3 sglang_harness/compact_mamba/check.py
python3 -m pytest -q \
  sglang_harness/runtime/checks sglang_harness/adapter \
  sglang_harness/driver/tests sglang_harness/pair_split/tests \
  sglang_harness/compact_mamba/tests --import-mode=importlib
```

The checks compile both patch payloads. They test two-state admission,
tracking boundaries, speculative rejection and finish, prefix copy locks,
write-through loads, direct host restore, source hashes, and exact rollback.
Full serving imports and GPU stream ordering remain GPU tests.

## GPU handoff

Only the host driver starts this test. Keep the current job unchanged.
Fetch the selected commit for the next boot. Verify the installed source
hashes before that boot. Keep all current production memory hooks, the
allocator, memory fraction 0.973, prefill limits, graph sizes, stripped draft,
and P2P setting matched with the control.

Set `SGLANG_MAMBA_COMPACT_STATE=1` in the server environment. The driver accepts
it through `--extra-env`. Keep `--pair-split --hicache --hicache-gb 20`, and use
`--slots 32 --mamba-slots 64`. Preserve the other extra environment values.
Require the active log:
`Mamba compact state active: two slots per running request`.

Run the GPU tests in this order:

1. Boot with 64 state slots and a resolved limit of 32 running requests.
   Complete target and draft graph capture. Record state bytes, physical and
   virtual KV capacity, free memory, and exact source hashes. The matched
   control used 128 slots and 650,880 virtual tokens. Measure the capacity
   gain. Do not add a one-million-token requirement.
2. Run the first 21,297-token image prefill. Then run text/image smoke and a
   repeated long prefix. Include MTP verification across a tracking boundary.
   Require no crash or hang.
3. Prove a real HiCache host reload with positive host-hit evidence. Compare
   fixed continuation log probabilities before and after reload and against
   a cold copy. Use the existing measured noise rule. Its complete prior
   floor is 0.079265075, with the existing two-times limit 0.1585301501.
   Exact generated-token agreement remains diagnostic.
4. Run the matched cold preload and a 120-second quick arm with 32 workers.
   Keep the prepared corpus and request order. Record actual running and
   waiting counts, throughput, host hits, acceptance, pool use, memory, and
   any error. The matched control achieved 268.3525 generation tokens per
   second. Apply no new throughput threshold.

Keep raw requests, responses, score records, and failed traces. A device hit
or a skipped checkpoint is not proof of host reload. Report a missing host
hit as incomplete. This code has CPU evidence only until the host records
the ordered GPU results.
