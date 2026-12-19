# Results

These measurements apply only to their listed profile, work, and run length.
Key-value (KV) means the attention cache. A short hot quick, a matched 600-second replay, and a full ARC evaluation are different workloads.

| Date | Run type | Conditions | Measurement |
|---|---|---|---|
| 2026-10-29 | Compact profile; accuracy review active | Four L4 GPUs; TP4; MTP2; 64 GPU Mamba slots; 256 host checkpoint slots; byte cache budget; shared host token table; internal INT3 chunks of 512 rows; cadence 4; native FP8 conversion; draft host backup; full decode graphs | 1,031,488 virtual KV tokens; 515,744 physical rows per rank; 1,045 MiB free per GPU after graphs. Model source: `a90a0e1`. |
| 2026-10-29 | Matched 600-second replay, 24 workers | Combined candidate; same saved replay tools and 104-history corpus; fresh cache salt | 414.052 generation tokens/s (+10.87%); 578.560 prefill tokens/s; mean/peak KV use 259,882/408,960; effective host hits 166,592; mean accepted draft length 2.3475; zero errors and retractions. |
| 2026-10-29 | Matched 600-second replay, 32 workers | Same combined candidate and sequence | 453.112 generation tokens/s (+4.13%); 662.400 prefill tokens/s; mean/peak KV use 305,870/466,560; effective host hits 172,544; mean accepted draft length 2.4198; zero errors and retractions. |
| 2026-10-29 | Storage and fixed-score checks | Four ranks; graph batches 32, 8, 24, 1, 16; 48 fixed continuation scores; natural 1,536-token host hit after 1,073,874 pressure tokens | 32 native INT3 comparisons passed. Four graph records were exact and stable. All 48 scores matched both saved cold controls. All 296 Mamba checkpoint tensor checks passed. The 16 fixed host-restored scores matched the resident scores. |
| 2026-10-29 | Expanded exact score check | Full compact candidate with native FP8 conversion; 12 long cases and 10 short cases; 128 fixed target tokens; two cold repeats; idle server | All 5,632 target scores and all top-20 score bits match both stored control repeats exactly. The target tolerance is zero. The native conversion minute counters show active use. |
| 2026-10-29 | Matched resident scores | Same 22-case cold history in frozen control and combined candidate; 14 cases, two repeats, 128 target tokens | All 28 records match target and top-20 bits exactly at the planned hit lengths. The older floor remains unchanged. |
| 2026-10-29 | Expanded host reload scores | 22 cases, two repeats, 128 target tokens; natural pressure above the device pool; both chunk-boundary and final-page checkpoints | All 44 records have positive host hits and zero device hits. Target and top-20 bits match the control exactly. |
| 2026-10-29 | Real draft-ID diagnostic | Separate idle-server test; four ranks; full-vocabulary argmax on the same real logits; graph capture excluded | Each rank records 1,003 forward calls and 1,002 extend calls with zero ID mismatches. There are 32 forward and 21 extend tie rows per rank. |
| 2026-10-29 | Saved seven-image request | Same combined candidate; 21,297 prompt tokens | Passed in 9.736 seconds with zero retractions. |
| 2026-10-28 | Saved baseline server profile | Four L4 GPUs; phase-2 paired QSA and compressed indexer cache; MTP2; shared stripped INT4 draft (0.41 GiB per GPU); memory fraction 0.973; legacy HiCache setting 20 per rank; Mamba cache 128; P2P off; decode graphs 1, 8, 16, 24, 32 | The server allocated 650,880 virtual KV tokens. It left 925 MiB free per GPU at boot. |
| 2026-10-28 | Matched 600-second replay, 24 workers | Saved baseline profile; same 104-history corpus and replay driver as the 32-worker arm | 373.442 generation tokens/s; 517.173 prefill tokens/s; mean/peak KV use 250,858/378,816 tokens; effective host-hit delta 31,616 tokens; zero errors. |
| 2026-10-28 | Matched 600-second replay, 32 workers | Same baseline profile, corpus, and driver as the 24-worker arm | 435.157 generation tokens/s; 520.640 prefill tokens/s; mean/peak KV use 298,916/451,712 tokens; mean/peak running requests 28.45/32; effective host-hit delta 44,224 tokens; zero errors. |
| 2026-10-28 | Full ARC-40 evaluation | Saved baseline profile; 24 workers; 40 tasks and 59 test rows | 27 of 40 tasks fully solved; 27.5 task points; 6,372.807 seconds (1.770 hours); no GPU out-of-memory failure. The server counted 1,916,478 decode tokens (300.727 tokens/s) and 1,968,256 effective host-hit tokens. |
| 2026-10-28 | Earlier profile attempt, rejected | Four L4 GPUs; phase-2 paired QSA; memory fraction 0.98; 691,392 virtual KV tokens | Boot and a 21,297-token image prefill completed, but the 32-history cold preload later failed with an out-of-memory error on a 40 MiB allocation with 34.44 MiB free. This profile is invalid for production. |
| 2026-10-28 | Historical base-runtime replay | Four L4 GPUs; 12 workers; 600 seconds; HiCache off/on | Generation throughput was 302.2/305.7 tokens/s. Both runs had zero errors. |
| 2026-10-28 | Historical short hot quick | Earlier phase-1 pair split with shared draft; 24 and 32 workers; 120 seconds | Generation throughput was 279.8/259.9 tokens/s. These quick results are not matched 600-second replays. |

Both matched replays used the same 104-history corpus, SHA-256 `a81404660ff535de109a0c8c7b6922c5b36d648408e88e5056af4636578e650c`, and the same replay driver from source commit `2924071c015fa6687fae828f765c047a26c7f261`, SHA-256 `556e4a2760905257b32824d6b82077e49f1caa2f57864786d8d10f221f7bd162`. Each arm ran for 600 seconds and had zero errors. The 24-worker result is 10.8% above the provided 24-worker vLLM reference of 337.1 generation tokens/s. The 32-worker result uses a different worker count. The saved baseline SGLang pool has 650,880 virtual tokens; the vLLM reference pool has 1,125,531 tokens. The replay means and peaks come from 60 metric samples. Host-hit values are effective host-hit counter deltas.

The native QSA target and draft host-copy check passes all 320 raw byte comparisons across four GPUs. It uses the installed direct copy operators and a dedicated transfer stream. The CPU copy tests cover both pair ranks.

The production defaults remain the saved baseline. The opt-in `compact_memory_speed_l4x4.json` profile contains the combined candidate. The short decode accuracy gate is open. The compact profile has 58.5% more virtual KV tokens than the saved baseline. Its decode rate is 10.87% higher at 24 workers and 4.13% higher at 32 workers. The byte budget selected 30,423,710,720 bytes per rank. It requested 256 recurrent checkpoint slots and allocated 257 entries. Live RAM can change this auto budget between boots.

The expanded cold score check uses one saved control reference. A corrected baseline restart reproduces all 20 earlier cases, or 2,560 target scores, against both stored repeats. Two added one-image cases each have two exact cold repeats. The full reference contains 22 cases and 5,632 target scores. All 28 device-cache records and 44 host-cache records have the planned hit length. Later candidates reuse these files. No baseline throughput replay ran during this capture.

The first reference launch used a host cache setting of 1 instead of the saved 20. The corrected launch uses 20 and ratio 4. Its accuracy pool is 640,512 virtual tokens, with 945 MiB free per GPU at boot. This does not replace the saved throughput baseline. The restart proves that the initial cold scores remain valid. All host reference records use the corrected launch.

Native FP8 conversion keeps two pipeline stages and four warps (`cvt.rn.f16x2.e4m3x2` inline PTX with signed canonical NaN restoration; see the microbenchmark section below). The candidate keeps the existing NCCL settings. The expanded candidate boot reproduces 1,031,488 virtual tokens and 1,045 MiB free on every GPU. The measured model source remains `a90a0e1`; the later reference work does not change its runtime code.

Two long cached cases initially differ from the stored control. Both disjoint feature groups and the composed source with the new features off give the same vectors as the full candidate. The frozen source reproduces every full-candidate target and top-20 score bit in all 28 device-cache observations after the same 22-case cold sequence. The raw older floor remains unchanged. The active floor uses the corrected request history. The image embedding cache is a possible cause; this mechanism is not yet isolated.

All ten short control cases fail the exact IDs-and-score test across three greedy and seeded repeats. That decode gate is inconclusive. The earlier short resident check still has nine exact baseline/candidate fixed-score pairs. The compact profile has not repeated the baseline full 40-task evaluation.

The full evaluation's local request ledger recorded 1,863,233 output tokens, or 292.372 tokens/s. This is a lower bound because seven requests that ended at the normal deadline lack final usage. The server decode counter and client output ledger count different events. Do not compare them as the same token measure.

The earlier memory-fraction-0.98 boot left 765 MiB free per GPU after graph capture. Its long prefill left 225 MiB. Those checks did not predict the cold-preload OOM and do not make that profile safe. Use the 0.973 profile measurements for the listed production replays and ARC run.

The full evaluation scored pass@2: a task counts only when each test output matches one of two allowed guesses. Task points include partial credit. The older vLLM ARC evaluation earned 14 of 40 task points and fully solved 13 tasks. It used a different output cap and server policy, so its score is not a matched model comparison.

## CPU validation

The complete source-tree CPU suite passed 306 tests and 82 subtests. It skipped 23 checks that need external source or archive fixtures. Python compilation passed for all 208 Python source files. The source-only runtime copy check verified all 125 embedded source files.

The combined CPU suite passed 426 tests and 97 subtests. It skipped 23 checks that need external files. The evaluation suite passed all 42 tests. Python compilation passed for all 271 versioned Python files. The CPU client and grid render check sent zero model requests. The local scorer reproduced both recorded task scores. The production command and environment matched the source after the documented renames.

The strict follow-up adds an optional real draft-ID diagnostic. It gathers
real local logits and compares the selected IDs with an independent full
vocabulary `torch.argmax`. Its capture counters reset before served calls.
A first GPU start exposed scalar CUDA indexing in this diagnostic. GPU
gather replaces that index. All 679 SGLang CPU tests and 58 subtests pass;
19 checks need external files and skip. The default bundle is 998,365 bytes. The minute diagnostic reports served calls, graph-shaped rows, and mismatch counts per process.

The default server ignores the request sampling seed unless deterministic
inference is enabled. That option forces Tree all-reduce and fixed NCCL
channels on TP4, so the follow-up does not enable it. Greedy score drift is
still unexplained. The seeded exact gate has no valid repeatable control
under the required default NCCL settings. The candidate stays opt-in until the required accuracy gates have a valid result.

The completed follow-up does not approve the candidate. All six historical
short controls vary across greedy or seeded repeats. The first output is
exact across all 18 greedy repeat pairs; score differences start at output
index 1, 2, or 3. This does not identify the cause.

The four-case decode-then-rescore comparison also does not pass. It records
eight generations and 32 scores. Nineteen of 32 finite metric checks fall
outside the two-repeat control range. Eight top-20 KL checks are
uninformative because the token sets have different support. The record
has no hit-plan or token-alignment error. Scoring starts from a prefix
checkpoint, so it does not prove the state after the whole generated span.
The full 40-task stability run did not start because the earlier gates did
not pass. Production keeps the saved baseline. The measured compact
candidate stays in `profiles/compact_memory_speed_l4x4.json`.

## Decode noise review and forced state trace

The declared eight-repeat candidate screen remains `OUTSIDE_FLOOR`. Seven
of eight comparisons pass. The `cb2d8a2c` NLL median remains outside the
frozen control range. This result does not replace the earlier two-repeat
result of 19 out of 32 finite checks outside the control range. Both records
remain in the evidence set.

The CPU review estimates a 36.9% to 39.1% chance of at least one false alarm
under its empirical equal-distribution models. No comparison remains
significant after correction for multiple tests. This review does not prove
a candidate defect. It does not prove equivalent output. Both questions
remain open.

Both diagnosis halves also report `OUTSIDE_FLOOR`. They are not a factorial
test. Both use draft host backup. They also use different compact-state and
host budgets. They cannot isolate one feature or a feature interaction.

The source-order fence audit found scheduler ordering
and per-layer first-use fences for recurrent,
convolution, and PLE state. This is source evidence. The byte observer can
check copied bytes, but it cannot prove transfer timing safety. The final forced-state collection recorded all 24 paths on each arm.
The state comparison is reported below.

Production keeps the saved baseline. The compact candidate remains
opt-in in `profiles/compact_memory_speed_l4x4.json`.

The complete forced-state control recorded all 24 planned paths. The candidate
recorded eight paths, then failed in the first host-pressure path at 11:46 EDT
on 29 October 2026. Its cache inserted a 1,984-token checkpoint, but the compact
pending-load validator hid that checkpoint during the internal rematch. The
repair records exact Mamba tree transfer destinations. It permits completed
resident ancestors. The first repair completed every forced token in its
first host-reload path, but the offline test reported three admitted requests
where it required 24. That test keeps its `ERROR` result. The next repair
permits separate request-slot restores from one host checkpoint. It retains
every load-lock record in a queue and releases each record on its own
acknowledgement. The original assertion test also keeps its `ERROR` result. The final repaired collection recorded all 24 paths. This repair does not change model weights or precision.

### Current forced-state status

The earlier `c79ec4d` candidate attempt timed out after 9 of 24 paths. The
offline eviction loop could leave shared cache checks in a different order
on each rank. This is a plausible timeout cause. No blocking stack was saved.
The test-only repair coordinates those decisions. All 285 experiment tests pass.
The final candidate recorded all 24 paths at 13:12 EDT on 29 October 2026.
The runtime source stays c79ec4d. All 684 source tests and 58 subtests pass;
19 external-fixture checks skip.

An offline join found exact byte lineage for 32 of 32 same-boot control loads.
The old control observer retains 32 owner or generation gaps. The earlier
failed campaign keeps its `ERROR` status. The join changes neither those
observer records nor the campaign status. The current
candidate remains opt-in. Production keeps the saved baseline. The full 40-task
candidate run has not started.

The earlier natural host reload matched its captured Mamba state and fixed
continuation scores, but its generated continuation IDs differed. Its status
remains `WARN`; it does not prove full decode equivalence. The earlier eight-
repeat decode result also remains `OUTSIDE_FLOOR`. The performance values above
remain specific to source `a90a0e1`; they are not measurements of `c79ec4d`.

The final native FP8 shadow assessor reports `MISMATCH`. A separate bounds
check finds 13,072 malformed or out-of-range records and 368 in-range records
with nonzero mismatch counts. The observer keeps records across forwards and
lacks per-graph buffer identity. These results establish neither a converter
defect nor native decode equivalence. Earlier exact cold scores remain valid
for their measured source. No new GPU test follows this comparison.

The final coordinated state comparison matched 33,584 rows across four ranks,
with zero unmatched rows. It recorded no storage, ownership-invariant or
verification-input failure. No state defect found in the captured operations that must preserve bytes. The old control retains 96 state-observation gaps.
The host assessor has zero direct failures and 192 overlapping old-control
gaps. The candidate has no host-assessment gap. Missing observations are not
passes. These counts do not establish equal accuracy.

The first captured activation difference is at target layer 1 output, row 1,
column 14, in the first prime's first verification. Earlier captured boundary
fields and attention-block IDs match. The control also varies between its own
repeats. Control inner-operation taps and recurrent-state bytes at that input
are absent. The cause remains unresolved.

The repaired source `c79ec4d` has no normal-profile capacity measurement or
matched performance replay. The earlier performance figures stay specific to
`a90a0e1`. Production stays on the saved baseline while the decode accuracy
gate remains open.

## Ada SM89 native FP8 PTX microbenchmark & decode cycle profile

An isolated 4× NVIDIA L4 (Ada Lovelace SM89, P2P off) kernel study profiled
both the full SGLang TP4/EP4/DCP2/MTP2 decode cycle and the native FP8 E4M3
conversion patch (`driver/vendor/qsa_native_fp8_conversion.py`,
`driver/vendor/apply_qsa_native_fp8_conversion.py`) inside
`sglang/srt/layers/attention/qsa/dcp_kernels.py::_dcp_sparse_attention`.

### Decode cycle bottleneck breakdown (PyTorch trace, 32 steps, 4× L4)

| Exclusive rank-0 cycle component | 24 workers (ms) | 32 workers (ms) |
|---|---:|---:|
| Target forward & target-check graph | 83.649 | 95.798 |
| Draft decode graph | 3.728 | 4.305 |
| Draft-extend graph | 7.563 | 9.212 |
| Other recorded GPU work (sampling, GDN fold, broadcasts) | 8.252 | 11.337 |
| No recorded GPU event (upper bound on local idle) | 2.172 | 2.056 |
| **Complete decode cycle** | **105.363** | **122.708** |

Within each cycle, native INT3 expert kernels account for 25.45–31.17 ms,
sparse attention (`_dcp_sparse_attention`) accounts for 13.63–14.37 ms (12
calls/cycle), and NCCL collectives account for ~19.2–21.9 ms. Default NCCL
settings beat both forced 1-channel and forced Tree all-reduce in isolated
4-rank CUDA-graph collective tests.

### Isolated `_dcp_sparse_attention` kernel speedup (`cvt.rn.f16x2.e4m3x2`)

Replacing manual integer bit-manipulation FP8→BF16 unpacking with Ada SM89's
native packed `cvt.rn.f16x2.e4m3x2` PTX instruction (followed by exact
FP16→BF16 cast and signed canonical NaN bit restoration) was benchmarked across
all 4 L4 ranks with independent seeds, 12 query heads, head width 256,
16,384-row local cache, 2,051 selected columns, and 15 cold-cache timed samples
per rank (each preceded by a 64 MiB L2 cache-eviction write outside the timed
region):

| Query rows | Original median (cold cache) | Native FP8 PTX median (cold cache) | Latency reduction | Kernel speedup | Registers (orig → native) |
|---|---:|---:|---:|---:|---:|
| 72 (24w decode) | 1.01683 ms | 0.35018 ms | **65.57%** | **2.90×** | 221 → 158 (0 spills) |
| 96 (32w decode) | 1.01786 ms | 0.35853 ms | **64.79%** | **2.84×** | 221 → 158 (0 spills) |
| 2,048 (prefill chunk) | 18.31987 ms | 6.78758 ms | **63.00%** | **2.70×** | 221 → 158 (0 spills) |

- **Bit-exactness (isolated & cold end-to-end):** All 256 FP8 E4M3 codes
  matched reference BF16 integer bit patterns on all 4 ranks (including signed
  canonical NaNs). Complete attention output and log-sum-exp bit patterns
  matched across ordinary, partially masked, and empty rows at 72, 96, and
  2,048 rows. In the expanded end-to-end cold server check (22 cases × 2
  repeats, 128 fixed target tokens), all **5,632** target log-probabilities and
  top-20 score bits matched the frozen baseline with zero tolerance while
  native conversion usage counters confirmed active kernel execution.
- **Pipeline-stage ablation:** Keeping `num_stages=2` with native FP8 beats
  `num_stages=1` at decode shapes (`0.350 ms` vs `0.386 ms` at 72 rows; 96 rows
  also regressed with 1 stage). Eight warps regressed isolated attention by ~54%.
- **Critical-path projection vs. end-to-end status:** Using per-rank median
  time saved, 12 decode calls project `8.00 / 7.92 ms` saved per cycle
  (`+8.22% / +6.90%` projected decode rate at 24w / 32w) and 60 prefill calls
  project `0.692 s` saved across six 2,048-token chunks (`~11.54%` of recorded
  GPU union time). These projections assume isolated kernel savings carry onto
  the critical path at steady hot clocks (`1,770 MHz` hot median vs `2,040 MHz`
  short microbenchmark median). End-to-end matched 600-second replays with the
  combined compact + native-FP8 candidate achieved **414.052 tok/s (+10.87%)**
  at 24 workers and **453.112 tok/s (+4.13%)** at 32 workers with zero errors
  and zero retractions.
- **Open accuracy-gate caveat:** Because the final forced-state live shadow
  assessor reported `MISMATCH` (`13,072` malformed/out-of-range sidecar records
  and `368` in-range nonzero counts from an observer lacking per-graph buffer
  identity) and greedy multi-step decode shows baseline nondeterminism under
  default NCCL settings, native FP8 conversion remains **opt-in**
  (`SGLANG_QSA_NATIVE_FP8_CONVERSION=1`, gated to Ada SM89 `(8, 9)` only)
  pending a dedicated per-graph-isolated decode equivalence check.
