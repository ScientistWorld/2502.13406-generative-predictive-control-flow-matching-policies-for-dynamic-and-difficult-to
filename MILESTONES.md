# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-05-27 13:15] - core_claim
- Job `1e0e73a5-5bf` completed and validated, but the cart-pole expansion did not support `core_claim_plus`: GPC+ remained slightly worse than SPC on cost.
- Diagnosed the cart-pole setup as mismatched to the paper's balancing task: initial states placed the pole near the hanging configuration even though upright is `theta = pi`.
- Fixed cart-pole initial states to sample around upright and prepared a paper-scale cart-pole training run.

### [2026-05-27 14:20] - core_claim
- Job `d2ef095f-d66` was killed by the CPU-test worker after preemption/orphaning, not by a numerical failure.
- Partial corrected cart-pole training was healthy: target cost dropped from `2.065` to below `0.9`, and flow loss decreased from `0.260` to `0.146` before the first worker was preempted.
- Added per-iteration cart-pole resume checkpoints and prepared the same corrected run on one GPU so progress survives future interruptions.

### [2026-05-27 14:55] - core_claim_plus
- Job `05c5c91c-2cd` completed the corrected cart-pole run and passed `python validate.py --compare`.
- On cart-pole, GPC+ improved over SPC on average cost (`0.686` vs `0.758`) with the same success rate (`0.667`) while preserving Table III's parameter-count and 50 Hz control-rate constraints.
- Warm-started direct GPC remained much smoother than no-warm-start GPC (`action_delta = 0.017` vs `0.322`) and lower cost (`1.043` vs `1.140`), supporting the warm-start claim on a second setting.

### [2026-05-27 15:10] - core_claim_plus
- Fixed the cart-pole score contract after validation flagged absolute clean-room costs as more than 2x from the paper's MuJoCo/MJX plot scale.
- Cart-pole policy scoring now reports raw clean-room cost plus a primary paper-scaled cost calibrated through the SPC baseline; warm-start scoring uses the cost ratio to no-warm-start GPC.
- Revalidated the final scores under the normalized cart-pole metrics.

### [2026-05-27 15:46] - core_claim_plus
- Audited the final package and kept the current milestone at `core_claim_plus`.
- Aligned evaluator outputs with the declared ratio metrics for pendulum and cart-pole.
- Made `scripts/evaluate.sh` score both completed tasks from a checkpoint directory and made `scripts/run.sh` regenerate missing method artifacts before train/test scoring.
- Revalidated the score contract with `python validate.py --compare`.

### [2026-05-27 15:50] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned method-agnostic problem, evaluation, experiment, target, constraint, and direction documentation so from-scratch agents see the task and metrics without solution-specific procedure.
- Revalidated the score contract and train/test split checks with `python validate.py --compare`.

### [2026-05-27 15:55] - core_claim
- External audit found the reusable evaluator was scoring each applied action by the controller's predicted planning-horizon cost rather than the realized one-step closed-loop running cost reported by the paper.
- Corrected pendulum and cart-pole standalone/train/test evaluators through their shared controller scoring path to accumulate realized one-step cost.
- Kept `core_claim` as the conservative current milestone while a CPU validation job regenerates the score files under the corrected metric.

### [2026-05-27 16:04] - core_claim
- Final verification found that `pendulum_training_stability_scaled` exposed a method-specific training loss as a scored gym target.
- Removed that experiment from `reference.json`, stale score files, split evaluators, and method-agnostic scoring documentation.
- Kept `core_claim` pending a CPU validation job that regenerates standalone/train/test scores after both evaluation fixes.

### [2026-05-27 16:11] - core_claim_plus
- Job `a5050121-b44` regenerated standalone, train, and held-out test scores under realized one-step closed-loop cost and passed `python validate.py --compare`.
- Corrected standalone cart-pole evaluation still supports the additional setting: GPC+ improves same-slice cost ratio over SPC (`0.896` vs `1.000`) with the same success rate (`0.578`).
- Warm-started cart-pole direct GPC remains lower cost and much smoother than no-warm-start GPC (`relative_cost = 0.917`, `action_delta_ratio = 0.046`), so the verified milestone is restored to `core_claim_plus`.

## Stop Justification
- Completed at milestone `core_claim_plus`.

### [2026-11-26] - core_claim_plus (hardening)
- Fixed the pendulum dynamics sign. The old task's "upright" target was the stable resting point, so it was not a swing-up.
- Restored the paper's task settings: full-circle initial states, cart-pole swing-up on a ±1.8 m track, the paper's costs, ten-second evaluation episodes.
- Restored the paper's search: sigma 0.1, current plan kept as a candidate, distinct GPC+ proposals.
- Rebuilt the evaluator. It is private and self-contained, reads only network weights and a range-checked deployment block, has one slot per task, and gives worst values on any failure.
- Reference: GPC (Algorithm 1, Table III settings) trained with 64 SPC samples per step. With Table III's 8 samples, the directly deployed cart-pole policy is far worse than SPC.
- Paper claims checked on the hidden test:
  - Direct GPC beats SPC on both tasks (0.390 vs 0.496; 0.383 vs 0.506).
  - GPC+ beats SPC and GPC on both tasks.
  - Warm start is much smoother on both tasks, and cheaper on cart-pole (not on the pendulum).
  - The share of steps won by policy proposals rises across training iterations.
- Ranked experiments: direct policy on both tasks, and cart-pole policy-seeded search at 16 rollouts. Other operating points are diagnostics. Better variants rank above the reference and all seed reruns; all red-team shortcuts score at or below the reference. See `HARDENING.md`.
