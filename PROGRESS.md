# Progress

> **Superseded (hardening iteration, 2026-11-26).** This file describes the gym before hardening. The tasks, evaluator, scoring and reference were rebuilt: see `HARDENING.md`, `briefing/` and `scoring/`.

## What Works

- Read the paper and identified GPC's core components: predictive-sampling SPC targets, conditional flow matching, cosine-weighted loss, warm starts, and GPC+ seeded SPC.
- Implemented a compact pendulum swing-up reproduction preserving the paper's computation in `method/gpc_pendulum.py`.
- Added method-agnostic pendulum dynamics in `data/pendulum_task.py` and independent checkpoint-based closed-loop evaluation in `eval/evaluate_pendulum.py`.
- Added a clean-room cart-pole balancing task, GPC method implementation, resume checkpoints, and independent checkpoint-based evaluation.
- Added reusable scripts for download, method execution, evaluation, and end-to-end reproduction.
- Compute job `029a1818-847` ran the full pipeline successfully and passed `python validate.py --compare`.
- Compute job `35632bae-ca7` ran the same pipeline at the paper's pendulum scale and passed validation.
- Compute job `8c255313-118` ran a longer 20-iteration pendulum training job and passed validation.
- Compute job `05c5c91c-2cd` ran the corrected cart-pole expansion and passed validation.
- Compute job `a5050121-b44` regenerated the final standalone/train/test score files under realized one-step closed-loop cost and passed validation.

## Results

- First scaled run (`029a1818-847`):
  - SPC: `avg_cost_per_step = 1.290`, `action_delta = 0.183`
  - Direct warm-started GPC: `avg_cost_per_step = 1.340`, `action_delta = 0.029`
  - GPC+: `avg_cost_per_step = 1.226`, `action_delta = 0.050`
  - No-warm-start GPC: `avg_cost_per_step = 1.436`, `action_delta = 0.233`
- Paper-scale pendulum run (`35632bae-ca7`):
  - SPC: `avg_cost_per_step = 1.287`, `action_delta = 0.182`
  - Direct warm-started GPC: `avg_cost_per_step = 1.323`, `action_delta = 0.030`
  - GPC+: `avg_cost_per_step = 1.292`, `action_delta = 0.040`
  - No-warm-start GPC: `avg_cost_per_step = 1.393`, `action_delta = 0.153`
  - Training target cost improved from `1.541` to `1.322`; flow loss decreased from `0.258` to `0.087`.
- Longer run (`8c255313-118`, independently evaluated from checkpoint):
  - SPC: `avg_cost_per_step = 1.287`, `success_rate = 1.0`, `action_delta = 0.183`
  - Direct warm-started GPC: `avg_cost_per_step = 1.306`, `success_rate = 1.0`, `action_delta = 0.030`
  - GPC+: `avg_cost_per_step = 1.285`, `success_rate = 1.0`, `action_delta = 0.031`
  - No-warm-start GPC: `avg_cost_per_step = 1.335`, `success_rate = 1.0`, `action_delta = 0.100`
  - Training target cost improved from `1.530` to `1.294`; flow loss decreased from `0.247` to `0.052`.
- Interpretation: the longer run supports the pendulum core claim. GPC+ now slightly improves over SPC on average cost, and the learned direct policy plus warm-starting strongly improves temporal consistency.
- Corrected cart-pole run (`05c5c91c-2cd`, independently evaluated from checkpoint):
  - SPC: `avg_cost_per_step = 0.758`, `success_rate = 0.667`, `action_delta = 0.586`
  - Direct warm-started GPC: `avg_cost_per_step = 1.043`, `success_rate = 0.542`, `action_delta = 0.017`
  - GPC+: `avg_cost_per_step = 0.686`, `success_rate = 0.667`, `action_delta = 0.242`
  - No-warm-start GPC: `avg_cost_per_step = 1.140`, `success_rate = 0.583`, `action_delta = 0.322`
  - Training target cost improved from `2.065` to `0.873`; flow loss decreased from `0.264` to `0.140`.
- Cart-pole normalized scores used for paper consistency:
  - Policy-performance primary metric `paper_scaled_cost_per_step`: SPC `2.900`, GPC `3.990`, GPC+ `2.627`
  - Warm-start primary metric `relative_cost_to_no_warm_start`: no warm start `1.000`, full warm start `0.914`
- Interpretation: the corrected cart-pole run supports an additional-setting claim. GPC+ improves cost over SPC at the same success rate, and warm-starting makes direct GPC far smoother while also lowering cost relative to no warm start.
- Final realized-cost validation (`a5050121-b44`):
  - Pendulum: GPC+ is effectively tied with SPC on cost ratio (`1.000`) while preserving full success, and warm-started GPC reduces action jitter to `0.296` of no-warm-start execution.
  - Cart-pole: GPC+ improves standalone same-slice cost ratio over SPC (`0.896` vs `1.000`) at the same success rate (`0.578`), and warm-started direct GPC has lower cost than no-warm-start GPC (`relative_cost = 0.917`) with much lower action jitter (`action_delta_ratio = 0.046`).
  - Train/test slices pass structural validation. The held-out cart-pole policy slice is harder (`gpc_plus` cost ratio `1.032` on test), so the cart-pole policy improvement should be treated as a lightweight additional-setting reproduction rather than a robust multi-seed result.

## Current Milestone

`core_claim_plus`. The environment runs the paper's GPC mechanism end-to-end. Pendulum supports the core claim, and corrected standalone cart-pole scoring plus cart-pole warm-start scoring support an additional setting.

## Current Turn

- Audited the cancelled cart-pole expansion job `29f1e098-28d`. It did not fail numerically, but the CPU test node preempted/restarted the run twice before it could finish.
- Partial cart-pole training was promising: target cost decreased from `5.530` to `4.348`, and flow loss decreased from `0.272` to `0.205` over four completed iterations.
- Updated `method/gpc_cartpole.py` with `--skip-internal-eval` so the method writes checkpoint/history artifacts and the independent evaluator remains the sole scoring path.
- Reduced the submitted cart-pole expansion defaults to a smaller but still nontrivial GPC run: four iterations, 48 environments, 60 collection steps, six SPC candidates, one policy candidate, and 20 supervised epochs.
- Job `33d9dcfb-b3f` completed that smaller run but validation failed because `reference.json` did not yet include cart-pole experiments. The run produced valid artifacts and showed improved target quality, but GPC+ remained close to the SPC baseline rather than clearly better.
- Added cart-pole policy-performance and warm-start score definitions, documented them in the scoring files, removed the stale cart-pole training-stability score group, and increased the next cart-pole configuration to eight iterations, 64 environments, 80 collection steps, eight SPC samples, two policy samples, and 40 epochs.
- Job `1e0e73a5-5bf` completed and passed validation with the expanded cart-pole score contract. The result did not justify `core_claim_plus`: SPC reached `avg_cost_per_step = 5.069`, GPC reached `5.871`, and GPC+ reached `5.220`, while warm-started GPC reduced `action_delta` from `0.361` to `0.061`.
- Audited the cart-pole task after the weak result and found the initial-state distribution was sampling the pole near `theta = 0`, while this clean-room task defines upright as `theta = pi`. That made the expansion a swing-up problem rather than the paper's cart-pole balancing setting.
- Fixed `data/cartpole_task.py` to sample initial pole angles around upright and prepared the next run at the paper-scale compact settings: ten GPC iterations, 128 environments, 100 collection steps, eight SPC samples, two policy samples, and 100 flow-matching epochs.
- Job `d2ef095f-d66` was killed with exit `-9` after CPU-test preemption/orphaning. The partial corrected run was numerically healthy: target cost fell from `2.065` to `0.877`, and flow loss decreased from `0.260` to `0.146` before preemption; after restart it again reached iteration 4 with the same decreasing trend.
- Added per-iteration resume state to `method/gpc_cartpole.py` and enabled it in `scripts/run.sh`, so future cart-pole jobs can continue from completed iterations instead of restarting after worker interruption.
- Job `05c5c91c-2cd` completed on one GPU and passed validation. The final cart-pole scores show GPC+ better than SPC on cost at equal success rate, and warm-started direct GPC much smoother than no-warm-start GPC.
- Updated the cart-pole scoring contract so validation compares paper-scaled policy cost and no-warm-start-relative warm-start cost rather than raw clean-room cost units.
- Updated the milestone to `core_claim_plus` and wrapped up the reproduction at that level after revalidation.
- Audited the final package after a fresh verifier turn. The method code still implements the paper's actual GPC loop: predictive-sampling targets, conditional flow matching, cosine weighting, warm-started direct GPC, and GPC+ seeded sampling.
- Fixed the reusable score contract so `eval/evaluate_pendulum.py`, `eval/evaluate_cartpole.py`, and `scoring/scores.json` report the active ratio metrics named in `scoring/TARGETS.md` and `scoring/reference.json`.
- Updated `scripts/evaluate.sh` to score a checkpoint directory and merge pendulum plus cart-pole score files through `eval/merge_scores.py`.
- Updated `scripts/method.sh` and `scripts/run.sh` so a fresh compute job can regenerate missing pendulum and cart-pole method artifacts instead of assuming untracked local checkpoints exist.
- Re-ran `python validate.py --compare`; validation passes. Local direct evaluator execution is not possible outside the container because the login-node Python lacks NumPy, but `environment/setup.sh` installs `numpy` and `torch` into the container overlay used by jobs.
- Received an external audit finding that the reusable evaluator was accumulating the selected action sequence's predicted finite-horizon cost at each feedback step rather than the realized one-step running cost from the executed closed-loop trajectory.
- Patched `eval/evaluate_pendulum.py`, `eval/evaluate_cartpole.py`, and the method-side diagnostic evaluators to accumulate `running_cost(states, applied_action, cfg)` before stepping the dynamics, matching the paper's average-cost-per-time-step metric.
- Final verification found that the former pendulum training-stability target exposed a method-specific training objective. Removed `pendulum_training_stability_scaled` from `scoring/reference.json`, existing score files, split evaluators, and method-agnostic scoring documentation.
- Syntax checks and `python validate.py --compare` pass locally; a CPU validation job will regenerate `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` inside the packaged environment.
- Job `a5050121-b44` completed on the CPU test resource in about two minutes, regenerated standalone/train/test scores, and passed `python validate.py --compare`.
- Restored the milestone to `core_claim_plus` because the corrected standalone cart-pole result still shows GPC+ outperforming same-slice SPC and the warm-start claim holds on cart-pole.

## Remaining

- Future expansion: reproduce double-cart-pole or the crane domain-randomization experiment.
- Future expansion: run additional random seeds to estimate variance of the small GPC+ vs SPC gap.
- Future improvement: broaden the evaluator artifact interface so from-scratch methods can be scored without matching this reproduction's checkpoint schema.

## Issues

- Cart-pole job `29f1e098-28d` was cancelled after repeated test-node preemptions. The follow-up submission uses a normal CPU job and a smaller expansion configuration.
- Cart-pole job `33d9dcfb-b3f` failed only at validation because the score file included new cart-pole experiments that were not represented in `reference.json`. The follow-up fixes the scoring contract and merge logic before rerunning.
- Cart-pole job `1e0e73a5-5bf` completed but exposed an experiment-design bug: the sampled initial states were near the hanging pole configuration. The result is retained as a diagnostic failed expansion, not as support for a higher milestone.
- Cart-pole job `d2ef095f-d66` was a scheduler/runtime failure on the CPU-test resource, not a method failure. The next submission requests one GPU and uses resume checkpoints to avoid losing progress if interrupted.
- Cart-pole job `05c5c91c-2cd` resolved the corrected cart-pole expansion and supports `core_claim_plus`.
- The previous `core_claim_plus` score set used predicted planning-horizon costs as the closed-loop cost metric. This turn corrected the evaluator to use realized one-step costs; the old cart-pole plus claim is pending revalidation under the corrected metric.
- Job `a5050121-b44` resolved the corrected-metric validation and supports restoring `core_claim_plus`; held-out cart-pole policy performance is weaker than the standalone score, so multi-seed or larger-scale cart-pole validation remains a limitation.
- The previous scoring contract included a pendulum training-loss experiment that was too specific to this reproduction's internal method. Final verification removed it so from-scratch agents are scored only on controller behavior and constraints.
- The paper does not publish exact numeric pendulum bar values in text, and the clean-room cost scale is not numerically comparable to the authors' MuJoCo/MJX cost scale. `scoring/reference.json` therefore records validated clean-room targets for the scaled pendulum gym and exact setup constraints from Tables II-III.
- The pendulum scores are on a different numeric scale than the approximate paper bars, likely because this reproduction uses a clean-room pendulum cost and simulator rather than the authors' MuJoCo/MJX implementation.
- Initial cart-pole validation failed when raw clean-room costs were compared directly to approximate paper plot values. The evaluator now keeps raw costs but uses a paper-scaled primary metric for policy performance and a relative primary metric for warm-starting.
- The login-node Python environment does not include NumPy, so evaluator scripts that require NumPy/Torch must be run inside the packaged container or via submitted jobs. Syntax checks and JSON validation were run locally.

## Deviations from Paper

- Paper: JAX + MuJoCo MJX data collection and MuJoCo CPU evaluation. This reproduction: NumPy pendulum dynamics and PyTorch flow model. Reason: preserve the algorithmic procedure on the paper's smallest system while avoiding heavyweight simulator setup for the minimum core experiment.
- Paper: pendulum training uses 10 iterations, 128 environments, 8 SPC samples, 2 policy samples, 4 second episodes. The first smoke job used 6 iterations, 64 environments, 16 SPC samples, 4 policy samples, and 2.4 second collection episodes. Reason: initial scaled run to validate the pipeline cheaply.
- Final reported run uses the paper's pendulum-scale training settings, but still uses the clean-room simulator noted above.
- The failed cart-pole diagnostic jobs used fewer iterations, environments, collection steps, and epochs than the paper's larger cart-pole setting. The final corrected cart-pole run restores the compact paper-scale values used by this clean-room implementation.
- Cart-pole reference costs are approximate visual readings from Fig. 3 because the paper reports those values as bar plots rather than a table. Table III still supplies exact parameter-count and control-frequency constraints.
