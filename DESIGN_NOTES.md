# Design Notes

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
- Changed the pendulum training-stability primary metric to `heldout_final_flow_loss` after the first real train/test run showed checkpoint-history target costs were byte-identical across slices. The history costs and legacy unsplit `final_flow_loss` now have zero ranking coefficient because they cannot detect train/test shortcut behavior.
- Aligned `reference.json` primary baselines with the finalized train/test split outputs after full validation exposed stale paper-plot and checkpoint-history values for cart-pole policy performance and pendulum flow validation. The split held-out flow loss uses a separate metric key so legacy `scores.json` remains comparable to its original unsplit flow-loss value.
- Added required `description` fields to every metric entry in `scoring/reference.json`.
- Reduced the weight of `pendulum_training_stability_scaled` from `0.10` to `0.05` because checkpoint history is easier to spoof than held-out closed-loop rollouts. Redistributed weight to pendulum and cart-pole policy rollouts.

## Runtime Concerns for Runner

- `validate.py --reference-only` passes, but its heuristic still warns that `eval/train/evaluate.py` and `eval/test/evaluate.py` regenerate rollouts. This is expected for closed-loop control scoring, but the runner should verify that scores actually change when checkpoint weights change. The evaluators read `.pt` checkpoint artifacts and load `model_state`; a future method must produce compatible checkpoint artifacts unless the interface is broadened.
- Success rates may saturate on pendulum for strong methods, so cost, SPC-normalized cost ratio, action smoothness, and parameter constraints should carry the distinction.
- Test and train differ by held-out RNG seeds, not by task family or dynamics parameters. This is calibrated for a lightweight repeated benchmark, but it mainly catches seed overfit and metric gaming rather than large distribution-shift failures.

## Real-Run Result

- Job `ad4f3ba9-5bd` completed successfully on CPU and generated `scoring/scores_train.json` and `scoring/scores_test.json`.
- The final split has 5 experiments, 11 method entries, and 63 metric values per slice. Method keys match exactly between train and test, no `null`/NaN values remain, and full validator checks pass after reference baselines were corrected to the finalized split metrics.
- Primary train/test gaps are small on pendulum, moderate on cart-pole policy performance, and non-identical for the held-out flow-validation metric. Cart-pole remains the hardest slice: GPC+ is near SPC on train and worse on test, while warm-starting still improves cost and action smoothness relative to no warm-starting.
