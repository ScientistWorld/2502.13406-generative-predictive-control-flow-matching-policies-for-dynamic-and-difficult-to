# Design Notes

> **Superseded (hardening iteration, 2026-11-26).** This file describes the gym before hardening. The tasks, evaluator, scoring and reference were rebuilt: see `HARDENING.md`, `briefing/` and `scoring/`.

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked train/test leakage with grep. There are no imports between `eval/train/` and `eval/test/`; both slices use neutral top-level rollout evaluators.
- Checked for hardcoded method-name defaults. Both scripts enumerate checkpoint artifacts from the input path and do not pin a method name.
- Checked for forbidden paper-agreement metric names in the train/test schema. The scored cart-pole metric no longer uses a `paper_*` name.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.

## Changed

- Added same-slice `cost_ratio_to_spc` metrics for pendulum and cart-pole policy performance. This rewards genuine controller improvement relative to the visible baseline and makes absolute simulator-scale shortcuts less useful.
- Added `relative_cost_to_no_warm_start` and `action_delta_ratio_to_no_warm_start` outputs where missing for warm-start comparisons. These directly test whether warm-starting preserves the claimed cost and smoothness benefits.
- Renamed the cart-pole scored metric from `paper_scaled_cost_per_step` to `cost_ratio_to_spc`; kept the plotted-scale value as `spc_normalized_cost_per_step` with zero coefficient for diagnostics.
- Removed the pendulum training-stability experiment from the gym score after final verification found that it exposed a method-specific training objective. The retained targets now score closed-loop behavior and fixed constraints rather than internal losses.
- Aligned `reference.json` primary baselines with the finalized train/test split outputs after full validation exposed stale paper-plot values for cart-pole policy performance.
- Added required `description` fields to every metric entry in `scoring/reference.json`.
- Redistributed experiment weights over the four retained closed-loop behavior targets: pendulum policy performance, pendulum warm start, cart-pole policy performance, and cart-pole warm start.

## Runtime Concerns for Runner

- `validate.py --reference-only` passes, but its heuristic still warns that `eval/train/evaluate.py` and `eval/test/evaluate.py` regenerate rollouts. This is expected for closed-loop control scoring, but the runner should verify that scores actually change when checkpoint weights change. The evaluators read `.pt` checkpoint artifacts and load `model_state`; a future method must produce compatible checkpoint artifacts unless the interface is broadened.
- Success rates may saturate on pendulum for strong methods, so cost, SPC-normalized cost ratio, action smoothness, and parameter constraints should carry the distinction.
- Test and train differ by held-out RNG seeds, not by task family or dynamics parameters. This is calibrated for a lightweight repeated benchmark, but it mainly catches seed overfit and metric gaming rather than large distribution-shift failures.

## Real-Run Result

- Job `ad4f3ba9-5bd` completed successfully on CPU and generated `scoring/scores_train.json` and `scoring/scores_test.json`.
- The final split had 4 retained experiments after removing the method-specific training-stability target. Method keys match exactly between train and test, no `null`/NaN values remain, and full validator checks pass after reference baselines were corrected to the finalized split metrics.
- Primary train/test gaps are small on pendulum and moderate on cart-pole policy performance. Cart-pole remains the hardest slice: GPC+ is near SPC on train and worse on test, while warm-starting still improves cost and action smoothness relative to no warm-starting.
