# Known issues and limits

- The frozen pair-split host save path omits draft compressed keys. The load
  path includes those keys. `SGLANG_QSA_DRAFT_HOST_BACKUP=1` adds the missing
  save to the target copy stream. It uses the existing host allocation.
  CPU copy tests pass on both pair ranks. The full combined candidate passes
  its fixed-score and 600-second replay checks. The native copy check passes
  all 320 raw byte comparisons across four GPUs.
  This option supports the active single-draft-pool profile.

- The compact profile uses memory fraction 0.973, 64 GPU Mamba slots, and 256
  host checkpoint slots. It has 1,031,488 virtual KV tokens. It left 1,045 MiB
  free on each GPU after graph capture. The saved 21,297-token seven-image
  request passed in 9.736 seconds.
- The compact profile gives 414.052 and 453.112 generation tokens/s at 24
  and 32 workers. Both 600-second replays have zero errors and retractions.
  The saved baseline gives 373.442 and 435.157 tokens/s. The compact pool
  has 58.5% more virtual tokens than the saved baseline.
- The saved baseline completed the full 40-task ARC run: 27 tasks fully
  solved and 27.5 task points in 1.770 hours. The compact server profile has
  not repeated that full evaluation. Its current accuracy evidence consists
  of storage checks and fixed continuation log probabilities.
- The earlier phase-2 profile at memory fraction 0.98 is invalid. It had 691,392 virtual KV tokens and 0.75 GiB free after graph capture; its first long prefill left 225 MiB. The 32-history cold preload then failed on a 40 MiB allocation with 34.44 MiB free. The earlier checks do not show that the profile can run reliably.
- A matched short device-versus-host check gives identical fixed token log
  probabilities at a 1,536-token hit. All 296 checkpoint tensor checks pass
  across four ranks. An earlier long cold-versus-host comparison gave a
  0.277902365 log probability difference and remains WARN.
- Generated IDs are not repeatable in either the saved baseline or the
  compact candidate. Three short resident repeats give different IDs in
  each profile. Their fixed continuation scores match exactly across all
  nine baseline/candidate pairs. The expanded cold gate now requires zero
  target-score bit differences. It passes all 22 cases in two repeats,
  including 5,632 target scores and all top-20 score bits. The stored
  control also repeats exactly after a corrected server restart.
  All ten short control cases fail the exact IDs-and-score test across
  three greedy and seeded repeats. The decode gate remains inconclusive.
  P2P remains disabled.
- The compact profile is opt-in during the expanded accuracy review. Production defaults use the saved baseline. Two long cached score differences also occur with the new features off. The frozen source reproduces all 28 full-candidate device-cache observations after the same 22-case cold sequence. The active warm floor records this history; the original floor remains unchanged. Reuse warm controls only with matched request history and cache hit length. The image embedding cache can change the vision batch; its numerical effect is not yet isolated.
- The 1,319 MiB auxiliary reserve comes from three separate probes. It does not measure one full-context forward, a separate draft forward, or graph capture. No measured native peak is available. Host B's combined profile is pending. The compact Mamba changes now pass the combined storage and replay checks. A full-context native peak remains unmeasured.
- CPU tests and controlled import tests cannot prove CUDA kernel compilation or production imports. A CPU test interpreter runs selected Triton kernel bodies; this still does not replace GPU tests.
- Some runtime tests need an installed SGLang tree and a published overlay archive. Set `SGLANG_RUNTIME_SITE` and `SGLANG_OVERLAY_FIXTURE_ROOT` to those local inputs to run the archive-dependent cases. Without them, those tests skip.
- One replay integrity test needs the large history corpus. Set `SGLANG_REPLAY_FIXTURE_ROOT` to the corpus directory to run it. The corpus is not included in this repository.
- The local kernel builder embeds the selected runtime patches and accepts the recorded asset inputs. It does not require new asset publication for this profile. The bundle builds on the CPU. A fresh Kaggle install has not run. No Kaggle push or competition submission ran.
- CPU source checks cannot prove L4 peer-to-peer transport. The phase-2 collective probe must run on the target host with P2P disabled and with the environment setting unset.
- The current split supports only TP4, PP1, DP1, two global KV heads, and the recorded Qwen4-Exp indexer geometry. It does not split draft cache storage or recurrent state.
- The compact-state profile uses 64 slots for 32 requests. CPU storage
  checks, four-rank pointer checks, and natural host restore checks pass.
  Use the combined installer and the
  [compact-state guide](../compact_mamba/README.md).
- The earlier QSA sparse-candidate reduction does not guarantee identical ranking for ties across different kernels. It uses stable score and group ordering within its reduction. The draft local top-1 port has separate exact-ID tests, including ties and padded vocabulary. Free generation varies in both resident baseline and candidate repeats.
- The earlier 12-worker replay used a different workload from the matched 24- and 32-worker 600-second replays. The 120-second hot quick is also a different workload. Do not compare their rates as matched results.

- The normal server ignores per-request sampling seeds without deterministic
  inference. On TP4, that option forces Tree all-reduce and fixed NCCL
  channel counts. It conflicts with the default-NCCL test rule and was not
  enabled. Greedy short decode score drift remains unresolved.

- The expanded combined test matches all 28 resident and 44 host records
  against the frozen control at equal hit lengths. Both checkpoint types
  pass. Its cold lane matches all 5,632 returned target scores and top-20
  bits. These checks do not close the short MTP2 decode gate.
- The separate real draft-ID diagnostic passes 1,003 forward and 1,002
  extend calls per rank. All four ranks have zero mismatches, including 53
  tie rows per rank. Graph-capture calls are excluded. The minute log now
  includes all diagnostic counters and a process ID.
- The post-decode test does not pass: 19 of 32 finite metric checks fall
  outside the control range; eight top-20 KL checks are uninformative.
  Its score restarts from a prefix checkpoint. A test of the state after
  the whole generated span remains open. The full 40-task candidate run
  has not started. Keep the candidate opt-in.
- The later eight-repeat screen remains `OUTSIDE_FLOOR`: seven of eight
  comparisons pass. The CPU review estimates a 36.9% to 39.1% false-alarm
  chance under its empirical equal-distribution models. No comparison is
  significant after correction for multiple tests. This does not prove a
  defect or equivalent output. Both remain unestablished. The two diagnosis
  halves also remain `OUTSIDE_FLOOR`. They use different memory budgets and
  both use draft host backup, so they are not a factorial test. The final
  forced-state collection recorded all 24 paths on each arm.
- The source-order fence audit found that the
  scheduler registers a load before it can process another prefix match.
  It also found per-layer waits for recurrent and convolution state, and a
  layer-0 wait for PLE context. The byte observer checks copy contents. It
  cannot prove transfer timing safety. Production keeps the saved baseline.
  The compact candidate stays opt-in.

- The forced-state test found a compact-cache selection error during a shared
  host reload. The second branch inserted 1,984 tokens, but its rematch
  returned zero device indices. The old validator excluded every ancestor of
  a pending host load. The repair tracks actual Mamba tree destinations and
  keeps resident ancestors available. The first repair blocked concurrent
  host-only matches and admitted three requests where the offline test required
  24. It completed every forced token, but its batch check warned. The next
  repair keeps a queue of load-lock records for one host checkpoint. Each
  request restores into its own slot. Each acknowledgement releases its own
  locks. The final repaired collection recorded all 24 paths.
  Production stays on the saved baseline.

- The earlier `c79ec4d` candidate attempt timed out after 9 of 24 paths.
  The offline eviction loop could stop in a different order on each rank.
  This is a plausible cause; no blocking stack was saved. A test-only repair
  coordinates those decisions and passes 285 CPU tests. The final candidate
  recorded all 24 paths at 13:12 EDT on 29 October 2026. The earlier timeout
  remains `ERROR`.
- An offline join found exact byte lineage for 32 of 32 same-boot control
  loads. The old control observer retains 32 owner or generation gaps.
  The earlier failed campaign remains `ERROR`. The join does not close
  those observer gaps.
- The earlier natural host reload matched captured Mamba state and fixed
  continuation scores. Its generated continuation IDs differed, so it remains
  `WARN` and does not prove full decode equivalence.
- The eight-repeat decode screen remains `OUTSIDE_FLOOR`. Its performance
  figures apply to `a90a0e1`, not the repaired `c79ec4d` source. The candidate
  stays opt-in, production keeps the saved baseline, and no candidate 40-task
  run has started.

- The final forced-state native FP8 shadow assessor reports `MISMATCH`, but
  its sidecars contain malformed and out-of-range counts. A separate bounds
  check finds 13,072 such records and 368 in-range records with nonzero counts.
  The observer lacks per-graph buffer identity. Its invalid readings do not
  prove a converter defect. Its in-range readings lack enough replay evidence.
  Native decode equivalence remains unestablished. Earlier cold score checks
  remain exact for their measured source.

- The final coordinated comparison matched 33,584 rows with zero unmatched
  rows and no recorded storage, ownership-invariant or verification-input
  failure. No state defect found in the captured byte-preserving operations.
  The old control retains 96 state gaps and 192 overlapping host gaps.
  The candidate has no host-assessment gap. The first captured arithmetic
  difference is target layer 1 output, row 1, column 14. Missing control
  operation taps and recurrent-state input bytes prevent cause attribution.
  The repaired source has no new normal-profile performance measurement.
  Accuracy remains unresolved. Production keeps the saved baseline.

- The image-token estimator omits configured image limits in the pinned
  processor. At small image limits this can select the decode-and-retokenize
  fallback and change reused prompt IDs. The optional
  `SGLANG_IMAGE_TOKEN_COUNTS_USE_CONFIG=1` installer supplies those limits.
  CPU checks prove counts, image features, and supplied non-image IDs on
  888 images under four image configurations. Full server output equality
  and speed still need a matched GPU check. The patch is installed source;
  setting the flag to zero later does not restore the original source.

- An explicit zero host-cache byte plan can become ratio sizing in the
  KV host constructor. The optional `SGLANG_HICACHE_RESPECT_ZERO_BUDGET=1`
  repair keeps only the existing padding page when the byte-budget option
  is also present. It does not restore missing recurrent checkpoints or
  change the budget policy. CPU constructor checks pass. Real allocation,
  cache transfers, generated IDs, and speed still need GPU checks.

- The 0.973 memory fraction can leave tight headroom for prefill
  activations on four L4 devices; operators should validate explicit memory
  fraction, prefill chunk size, and maximum prefill token overrides on the
  target host before raising concurrency. CPU checks prove launch argument
  validation only; they do not prove GPU memory sufficiency or numerical
  equivalence.
