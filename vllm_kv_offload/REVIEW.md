# Review of the handoff

The portable unit is a three-stage source port. It extends vLLM's native
OffloadingConnector. It does not implement a separate serving engine.

The scheduler offers committed whole pages and accepted recurrent checkpoints.
It pins source blocks while transfers run. The worker keeps actual per-layer
views and group references. The native manager owns a fixed host pool.
It publishes stored state after the expected worker completions.
A later lookup needs a consistent checkpoint across the required cache groups.

The recurrent reload defect selected the wrong GPU bytes before the host store.
All 532 reloaded buffers could match their host stores while those stores held
wrong state. The independent logical-owner byte comparison found the defect.
The stride repair uses actual row strides and checks overlap within each group.

A separate capacity defect let the scheduler address host slots outside the
worker allocation. The repair preserves full group sizes before flattening.
Both repairs are required. The order is rebased port, reload fix, then capacity fix.

Earlier generic per-layer registration exposed another sizing issue. Several
cache groups can reuse one GPU allocation. Separate compact host views need
coherent scheduler and worker accounting. Keep the conservative group accounting
in this port. Do not use the GPU allocation size as a substitute for host row size.

The final proof uses four L4 GPUs, TP4, and MTP off. See evidence/SUMMARY.md.
It does not prove MTP2, TP1, other GPUs, or six A100 GPUs.
Earlier short G4 results used a different target-only design with draft replay.
A later 12-history MTP2 reload failed exact outputs and first log probabilities.
Those results do not supply missing proof for this direct-transfer package.

The completed-state rules still matter for a future MTP2 port. Bind state to the
accepted frontier and the next token. Preserve image and cache-salt identity.
Wait for draft proposal writes before publishing draft state. Prove the actual
ring-buffer dependencies at the chosen boundary. A copy round trip alone cannot
prove that the chosen source or checkpoint is correct.

The package adds warning-only installer and memory diagnostics. Original
reference modules retain their validation code. The receiving agent must merge
valid fallback behavior into a different stack. It must not suppress errors and
continue a transfer with an incomplete owner set or guessed memory layout.

The package excludes model weights, task records, images, answers, account files,
and large logs. Small JSON extracts preserve source hashes and scope limits.
REDACTIONS.json records removal of public references from comments and diagnostic
messages in the snapshots. The proven reload worker remains byte-identical.
