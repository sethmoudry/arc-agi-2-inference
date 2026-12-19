# Proof summary

These receipts describe the existing four-L4 TP4 test with MTP off.
They are small extracts. No GPU test ran to build this handoff.
No prompt, token sequence, image, task answer, or large log is included.
`provenance.source_sha256` identifies the original local receipt.
History labels replace task identifiers. Machine-specific paths were removed.

| Check | Result | Receipt |
|---|---|---|
| Four matched histories after the stride repair | 512 output token IDs and 16 recorded probabilities matched exactly; 4 completed loads. | matched_history_diagnostic.json |
| Final capacity repair check | All four histories had exact token IDs and recorded probabilities; 86 completed stores and 4 completed loads. | reload_and_bytes.json |
| Independent logical-owner byte check | 1,220 required pages passed across four GPU processes. Each process recorded 317 pages including the ring; 12 ring pages differed per process. Those raw ring pages were excluded from the required comparison. | reload_and_bytes.json |
| Guarded asynchronous replay | 600.0198 s, 32 turn records, zero errors. All four ranks later removed the copy guards. | guarded_async_replay.json |
| Normal asynchronous replay | 12, 20, and 24 workers each completed 600 s with zero errors. Copy guards and blocking CUDA were off. | normal_async_replays.json |
| Best tested normal rate | 310.9618 generated tokens/s at 24 workers, from counter deltas. This is mixed full-history replay, not isolated decode. | normal_async_replays.json |

The four-history correctness diagnostic used an idle GPU-only prefix reset.
It retained the host cache. This does not prove natural eviction by itself.
The earlier source report also records a later natural-eviction pass.
This handoff does not include that large trace or claim independent reproduction.
The ring omission is scoped to the tested no-MTP model path.

An old row width of 458,752 bytes selected incorrect recurrent source pages.
The actual row stride was 2,924,544 bytes. A separate capacity failure selected
slot 657 when the worker only allocated slots 0-646.
The three packaged stages contain both repairs.
The final reload worker SHA-256 is
`1de1186064c6c4e04da6bafaf007d26d9bd970618f7bb9f7cc915352a5790385`.

The original CPU reports record 56 final tests and four subtests, 287 port tests,
10 reload tests, and seven exact-source installer checks. Those suites overlap.
They are not the small portable suite in this ZIP. The portable suite has 30 tests.
See cpu_validation.json for the fresh extracted-copy run.

MTP2 remains in progress. A later MTP2 test proved host reload for 12 histories
but failed exact outputs and first log probabilities. Its root cause was not
proved by the stored records. The draft completion and boundary rules remain
open GPU validation work. TP1, other GPUs, and six A100 GPUs remain unproved for
this source. An update will follow when the new evidence is ready.
