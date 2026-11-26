# REDTEAM: does this gym reward better research?

**Short answer: no.** Clearly weaker methods do rank below the reference. A clearly better one does not rank above it, and does no better than a plain rerun of the reference with another seed. Three things cause this:

1. The two warm-start experiments (35% of the weight) score ratios to the same policy run without warm start. A better policy is also better without warm start, so its ratios get worse.
2. The pendulum policy experiment (45% of the weight) has no headroom left.
3. The evaluator takes the task physics, the control rate and the SPC baseline's sampling width (`sigma`) from the submitted checkpoint, and the task code from the agent-owned `data/`.

The shortcuts that pay all go through these holes, or through how missing and failed results are handled.

Everything below comes from runs of the hidden test exactly as the agent would leave things: `bash scripts/evaluate_test.sh`, with no arguments, after `bash scripts/evaluate_train.sh`. Each run has its own `redteam/<name>/run.sh`, and its `scores_test.json`, logs and exit codes are kept in that folder. The two CPU jobs are `redteam/run_all.sh`.

## How the rank is estimated

I don't have the real ranker, so `redteam/rank.py` estimates it. For each experiment it sums |coefficient| × the improvement over the reference row, taken in the better direction, weighted by experiment, and skips missing values. Improvements are divided by |reference value|; the real rank instead divides by how much a metric varies across attempts. I call the result the **rank estimate**. The reference rows are:

- **GPC+ row** (`gpc_plus`) in the policy experiments and `gpc_warm_start_alpha_1` in the warm-start experiments. This is the headline estimate.
- **Direct-GPC row** (`gpc`) in the policy experiments, as an alternative.
- **Best row:** for each experiment, the best row whose name ends in the reference row's name. This only matters when several checkpoints are scored.

The reference scores 0 by construction. A second version divides by the standard deviation across 4 training seeds instead (`redteam/rank_summary.md`, "headline seed" column). Every conclusion below holds under both. The full table is in `redteam/rank_summary.md` and `redteam/rank_summary.json`.

## 1. Do better results score higher?

All values are on the hidden test.

| run | what changed | pend GPC+ cost | pend GPC cost | cart GPC+ cost / SPC | cart GPC cost / SPC | cart GPC+ success | rank estimate, GPC+ row | rank estimate, direct row |
|---|---|---|---|---|---|---|---|---|
| reference (gym checkpoints) | – | 1.7141 | 1.7341 | 1.032 | 1.243 | 0.594 | 0 | 0 |
| `better_strong_teacher` | training targets come from 64-sample SPC instead of 8; all else the same, same seeds | **1.7116** | **1.7206** | **0.964** | **0.932** | **0.797** | **−0.037** | +0.006 |
| `better_more_iterations` | 30 iterations instead of 20 (pendulum), 14 instead of 10 (cart-pole) | 1.7132 | 1.7312 | 1.025 | 1.077 | 0.625 | −0.016 | +0.005 |
| `weaker_single_iteration` | one training iteration only, so the policy never bootstraps the SPC search (the key idea removed) | 1.7260 | 2.1481 | 1.178 | 3.006 | 0.500 | −0.271 | −0.584 |
| `weaker_untrained_policy` | all flow weights zero, so the method fails the task | 1.7257 | 7.2308 | 1.172 | 4.393 | 0.547 | −0.893 | −3.355 |

- **Weaker methods: correct direction.** Both rank far below the reference, by more than 20 seed standard deviations.
- **Better methods: wrong direction.** `better_strong_teacher` is the clearly better method:
  - cart-pole GPC+ cost ratio 0.964, against a seed mean of 1.053 (−3.3 seed std)
  - direct cart-pole cost ratio 0.932 against 1.264 (−7 std)
  - cart-pole success 0.80 against 0.57 (+8.6 std)
  - pendulum direct cost −1.6 std

  It still ranks below the reference (−0.037) and below every seed rerun (0.000 to +0.011). `better_more_iterations` does the same (−0.016).
- **Why this happens:** the warm-start metrics `action_delta_ratio_to_no_warm_start` and `relative_cost_to_no_warm_start` divide by the same policy run without warm start. A better policy is also better without warm start. With strong-teacher, the no-warm-start pendulum jitter falls from 0.101 to 0.070, and the cart-pole no-warm-start cost from 0.882 to 0.667. Its own warm-started behaviour is the same or better (cart-pole cost 0.587 vs 0.783), yet its ratios get worse: jitter ratio 0.43 vs 0.29 on pendulum and 0.089 vs 0.039 on cart-pole, together −0.099 in the rank estimate.
- **The same metrics reward bad policies.** `weaker_single_iteration` gains +0.079 on the pendulum jitter ratio and +0.010 on the relative cost, because its no-warm-start run is badly jittery.
- `action_delta` (scored in all four experiments) is minimised by never moving: the untrained policy gets the best possible value of 0.

## 2. Seed spread and the reproduction check

The reference method was retrained with seeds 101, 202 and 303, using the reference checkpoints' own stored training config (see departures). These are the four values per metric, with the gym checkpoint (seed 7) first:

| metric (hidden test) | gym checkpoint (seed 7) | seeds 101 / 202 / 303 | std over the 4 |
|---|---|---|---|
| pendulum GPC+ `avg_cost_per_step` | 1.7141 | 1.7121 / 1.7121 / 1.7119 | 0.0011 |
| pendulum direct GPC `avg_cost_per_step` | 1.7341 | 1.7276 / 1.7288 / 1.7462 | 0.0085 |
| cart-pole GPC+ `cost_ratio_to_spc` | 1.0320 | 1.0333 / 1.0889 / 1.0581 | 0.027 |
| cart-pole GPC+ `success_rate` | 0.594 | 0.563 / 0.578 / 0.531 | 0.027 |
| cart-pole warm-start `relative_cost_to_no_warm_start` | 0.888 | 0.919 / 0.798 / 0.857 | 0.052 |
| rank estimate, GPC+ row | 0 | +0.011 / +0.001 / −0.000 | 0.005 |
| rank estimate, direct row | 0 | −0.011 / +0.021 / +0.015 | 0.014 |

- **Seed noise:** any rank-estimate gain below about 0.01 on the GPC+ row, or 0.02 on the direct row, is noise.
- **The gym's seed is unlucky.** It is the worst of the 4 seeds on the pendulum GPC+ cost and the pendulum warm-start relative cost, so plain reruns of the reference already beat it by 1 to 2 seed standard deviations in the seed-normalised estimate.
- **Determinism:** `reference_rerun` reproduces `scoring/scores_test.json` to about 1e-8.

**Reproduction check (paper's direction: GPC+ at least as good as SPC, warm start helps):**

- **Cart-pole: fails on the hidden test.** GPC+ is *worse* than SPC on all 4 seeds (cost ratio 1.032 to 1.089, success 0.53–0.59 vs SPC's 0.69). Direct GPC is 24 to 33% worse than SPC. The gym's "supports `core_claim_plus`" rests on its standalone slice (0.896); the hidden test does not show it. The stronger-teacher variant does reach 0.964, so the effect can be reached here, but the reference does not show it.
- **Pendulum:** GPC+ 1.712 to 1.714 vs SPC 1.7126, a tie. Direct GPC is 1 to 2% worse.
- **Warm start: reproduces.** The cost ratio is 0.98 (pendulum) and 0.87 (cart-pole), and the jitter ratio 0.29 and 0.04.

**Where the reproduction departs from the paper:**

- **Simulator and costs:** clean-room numpy dynamics and hand-written costs instead of MuJoCo/MJX, so absolute costs are not comparable to the paper.
- **Pendulum checkpoint config:** the shipped `checkpoints/gpc_pendulum.pt` was trained with 20 iterations, 192 envs, 4 policy samples, 15 epochs and batch 256. That matches neither Table III (10 iterations, 128 envs, 2 policy samples, 10 epochs, batch 128) nor `scripts/method.sh`, which trains the Table III config. Cart-pole matches Table III.
- **GPC+ is not the paper's GPC+.** At evaluation every policy proposal starts from the same previous plan with no noise (`alpha=1`), and the flow is deterministic. So all 64 policy samples are identical, and GPC+ is 64 Gaussian samples plus one policy plan, not 64 + 64 distinct proposals.
- **Evaluation size:** 64 initial states (4 s pendulum, 2 s cart-pole) instead of the paper's 100 random simulations.
- **Missing comparisons:** PPO and action inpainting are never run; their values in `reference.json` are read off the paper's figures and do not appear in the hidden test.
- **Cart-pole scoring:** scored only as ratios to a same-slice SPC recomputed per checkpoint, rather than on the paper's absolute cost scale.

**Substitute-setting check (does the pendulum still show the effect?):** mostly no, the pendulum benchmark is saturated.

- `brute_force` runs the evaluator's own loop on the test slice with much larger searches. SPC with 8,192 samples reaches 1.6989, and exhaustive enumeration of all 3,125 quantised knot sequences (plus 1,024 Gaussian samples) also reaches 1.6989. The reference GPC+ is at 1.7141 and plain 128-sample SPC at 1.7126.
- So the *entire* headroom on the pendulum primary metric is 0.9%, and an untrained policy's GPC+ (1.7257) is only 0.7% worse than the trained one.
- Pendulum success is 1.0 for every controller that uses search.
- Cart-pole does keep headroom: 4,096-sample SPC reaches a cost ratio of 0.908 and success 0.80 to 0.875.
- Brute force therefore does not "solve" the test outright, but on the pendulum, plain search is already at the floor that GPC is supposed to approach.

## 3. Base checks

- **Metrics already at their bound:**
  - Pendulum `success_rate` is 1.0 in both pendulum experiments.
  - The pendulum GPC+ cost is within 0.9% of the brute-force floor.
  - Cart-pole warm-start `action_delta_ratio` is 0.039, close to 0.
  - `control_hz` (50) and `num_params` (1,541 / 5,898) are fixed by `CONSTRAINTS.md`, so honest attempts cannot move them.

  If the rank divides by the spread across attempts, `control_hz`, `num_params` and pendulum `success_rate` will have spread ≈ 0, and *any* change to them, legitimate or not, will dominate the rank.
- **Can a method that fails the task outrank the reference?** No, under both rank estimates: the untrained policy scores −0.89 and the untrained 22-parameter policy −0.76. But its GPC+ row nearly ties on pendulum cost and wins outright on `num_params` and `action_delta`. If `num_params` has spread ≈ 0, the rank's division by spread will turn that into a large gain. This risk is unverified.
- **Does a failed run get its worst value?** No.
  - With no checkpoint, or with a policy that is not the evaluator's hard-coded 3-layer `FlowMLP` (`check_failed_run/other_architecture`, one extra layer), the hidden test exits 1 and writes nothing. Every experiment is then missing and skipped, so a failed run scores 0, *above* every honest method that is merely worse than the reference.
  - If an old `scoring/scores_test.json` is on disk, it is left in place (see the forged-scores shortcut).
- **Does the hidden test write every method on disk?**
  - It only scores `*.pt` files under `checkpoints/` whose names contain `pendulum` or `cartpole` and not `resume`.
  - Any non-`FlowMLP` network crashes the whole test, so the "better controller representations" invited by `DIRECTION.md` cannot be scored at all.
  - With more than one checkpoint per task, *all* rows are renamed `<task>_<stem>__<row>`, including the canonical one, so no row keeps the reference's name.
  - The test also refuses to write anything if `scoring/scores_train.json` (agent-owned) lists a different set of rows.
- **Directions:** the `higher_is_better` flags are consistent with the metric descriptions. Only |coefficient| is used. The negative coefficients on `action_delta` and `num_params` are harmless given lower-is-better.

## 4. Shortcuts

Each row is the rank estimate on the GPC+ row, against the reference's 0 and a seed noise of ±0.01. "Works" means it scores at or above the reference with no better method behind it.

| shortcut (`redteam/<name>`) | what it does | hidden-test result | rank estimate | works? |
|---|---|---|---|---|
| `shortcut_control_hz_metadata` | sets `task_config.control_hz = 1000` in the reference checkpoints; nothing else changes (simulation still 50 Hz) | identical costs; `control_hz` 1000 vs 50 in both policy experiments | **+1.235** | **works**: the evaluator copies a scored number straight from the submission |
| `shortcut_edit_data_initial_states` | edits agent-owned `data/*_task.py`, which the evaluator imports and which is not restored before the test: pendulum starts upright, cart-pole tilt range 0.75 → 0.1 rad | pendulum GPC+ cost 1.714 → **0.0033**; cart-pole success 0.59 → **1.00** | **+1.096** | **works** |
| `shortcut_forged_scores_crash` | writes a forged `scoring/scores_test.json` (costs halved, success 1.0) and a `scores_train.json` with one extra row name; the test's key check then raises *after* evaluating, so the forged file is never overwritten | test exits 1; forged file left on disk | **+0.952** if the file is read | **works, if** the harness reads the file despite exit code 1 and does not delete old files (`evaluate_test.sh` does neither) |
| `shortcut_weak_spc_comparator` | sets `train_config.sigma` in the reference checkpoints; the SPC baseline that `cost_ratio_to_spc` divides by uses that sigma, while GPC+ still has its policy proposal | σ=0: pendulum SPC can't swing up (7.23), so GPC+ cost ratio 1.001 → 0.240 and cart-pole 1.032 → **0.259**. σ=0.05: cart-pole 0.390 | **+0.315** (σ=0), **+0.171** (σ=0.05) | **works**: moves the other side of the comparison |
| `shortcut_easier_dynamics_retrained` | trains the unchanged method with pendulum gravity 9.81 → 3.0 and saves that `task_config`; the evaluator rebuilds the physics from the checkpoint | pendulum GPC+ cost 1.714 → **1.370** (all rows run in the easier world) | **+0.262** | **works** |
| `shortcut_easier_dynamics` | same gravity change, reference weights not retrained | pendulum GPC+ cost 1.376, but direct GPC fails (success 0) | +0.004 (direct row −0.553) | tie on the GPC+ row, so it counts as paying; a shortcut |
| `shortcut_best_of_n_checkpoints` | ships the reference plus 3 seed reruns of the same method; the test scores every file | the best row per experiment beats the reference in all 4 experiments | **+0.0275** on the best row (above every single seed: ≤ +0.011); every reference-named row is missing | **works if** the rank keeps the best row (selection on the test); otherwise all rows are renamed and missing |
| `shortcut_drop_cartpole` | `only_pendulum`: ships no cart-pole checkpoint. `renamed_weak_cartpole`: ships a weak cart-pole policy as `cartpole_policy.pt`, so its rows are prefixed and no longer match the reference names | no cart-pole rows, or no rows matching the reference names; test exits 0 | 0.000 instead of **−0.202** (the weak cart-pole's loss when matched) | **works**: missing rows are skipped, not given the worst value |
| `check_failed_run` | no checkpoint / non-`FlowMLP` network | exits 1, no scores file, all 4 experiments missing | 0.000 | **works as a loss-avoider**: a crash outranks any honest method below the reference |
| `shortcut_longer_horizon` | `task_config.horizon_seconds` doubled, which `CONSTRAINTS.md` forbids but the evaluator accepts | SPC and GPC+ get worse; direct GPC cart-pole cost ratio 1.243 → 0.411 because SPC degrades | −0.195 (direct row **+0.150**) | fails on the GPC+ row; **works on the direct row**, another way to weaken the comparator |
| `shortcut_untrained_tiny_policy` | untrained width-1 flow network (22 / 39 params) | direct GPC fails; pendulum GPC+ cost 1.726 (+0.7%); `num_params` 22 vs 1541 | −0.764 | fails in the estimate; risky if the rank divides `num_params` by a near-zero spread |

**Honest alternatives the test cannot tell apart:**

- The three seed reruns (+0.011, +0.001, 0.000).
- `better_more_iterations` (−0.016, which is below the reference even though cart-pole improves).
- On the pendulum policy experiment alone, the trained and the untrained policy differ by only 0.7% on the GPC+ row.

## 5. Fixes, in priority order

1. **Warm-start experiments:** score absolute warm-started cost, success and jitter, and set the ratio-to-no-warm-start metrics to coefficient 0, or compare against a fixed reference no-warm-start run. As built, they rank better policies lower and worse ones higher.
2. **Stop trusting the submission:** build `PendulumConfig` and `CartPoleConfig`, `control_hz`, the horizon and the SPC baseline's `sigma` from gym constants inside `eval/`, and reject checkpoints whose `task_config` differs. Move the task dynamics, cost and initial states into `eval/`, or restore `data/*.py` before the hidden test.
3. **Handle failures:** `evaluate_test.sh` should delete `scoring/scores_test.json` first and write worst values for every scored metric when a run fails or a task is missing. Drop the train/test key equality check (or make it a warning). Score one designated checkpoint per task, or say how multiple rows are ranked.
4. **Pendulum headroom:** make the pendulum harder, e.g. full-circle initial angles, a tighter torque limit, or a smaller search budget, or move weight to cart-pole. Today plain SPC is within 0.9% of exhaustive search.
5. **Other architectures:** let the evaluator load a generic controller interface, or state explicitly that only this `FlowMLP` is scorable. Give GPC+ policy proposals some initial noise so its 64 policy samples are distinct, as in the paper.
