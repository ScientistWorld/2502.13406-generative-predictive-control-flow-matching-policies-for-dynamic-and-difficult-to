# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 00:00] - core_claim
- Existing pendulum GPC run executes the paper's SPC-to-flow-matching loop end to end.
- Reproduced the scaled pendulum core claim: GPC+ is competitive with SPC, and warm-started direct GPC greatly reduces action jitter at 50 Hz.
- Current turn adds a cart-pole implementation for a `core_claim_plus` attempt.

### [2026-05-27 13:00] - core_claim
- Cancelled cart-pole job `29f1e098-28d` after repeated CPU test-node preemptions before completion.
- Partial logs showed the cart-pole GPC loop was numerically healthy: target cost decreased from `5.530` to `4.348` and flow loss decreased from `0.272` to `0.205` over four iterations.
- Reduced the follow-up cart-pole run size and removed duplicate in-method evaluation so the independent evaluator can score the checkpoint within a normal CPU job.

### [2026-05-27 13:08] - core_claim
- Job `33d9dcfb-b3f` completed cart-pole training and evaluation but failed validation because the new cart-pole score groups were missing from `reference.json`.
- Added cart-pole policy-performance and warm-start experiments to the scoring contract using approximate Fig. 3 values and Table III constraints.
- Fixed `scripts/run.sh` to validate the reference before regeneration, remove stale `cartpole_*` scores during merge, and retry cart-pole with a stronger configuration.

## Stop Justification
- Not stopped. Preparing a follow-up job to test the same GPC procedure on cart-pole.
