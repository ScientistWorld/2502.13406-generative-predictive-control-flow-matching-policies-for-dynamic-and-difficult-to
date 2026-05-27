# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. The implemented method, checkpoint artifacts, reusable evaluators, train/test scoring files, and milestone log were already present. Static validation passed, but final audit found two score-design issues that required a conservative temporary downgrade to `core_claim` while corrected score files are regenerated.

## Issues Found

- Critical: the reusable evaluator had been accumulating the selected action sequence's predicted finite-horizon cost at each feedback step instead of the realized one-step closed-loop running cost.
- Critical: `pendulum_training_stability_scaled` exposed a method-specific training objective as a scored gym target.
- Minor: several method-agnostic or method-safe documentation files used solution-specific labels and procedure language. This could leak the paper's approach to from-scratch agents.
- Minor: `validate.py` emits heuristic warnings for `eval/train/evaluate.py` and `eval/test/evaluate.py` because they use deterministic random held-out states. Manual inspection confirms both evaluators read checkpoint artifacts, load `model_state`, enumerate methods from the checkpoint directory, and write train/test slice metadata.
- Limitation: the environment uses clean-room pendulum and cart-pole dynamics rather than the paper's original MuJoCo/MJX setup. Scores are therefore reported on scaled or ratio metrics where absolute cost units differ.

## Fixes Applied

- Corrected pendulum and cart-pole standalone/train/test evaluators to accumulate realized one-step running cost.
- Removed `pendulum_training_stability_scaled` from `scoring/reference.json`, existing score files, the standalone/split evaluators, and method-agnostic scoring documentation.
- Cleaned `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to keep problem/evaluation descriptions method-agnostic or method-safe.
- Re-ran `python validate.py --compare`; scoring, import separation, train/test rewiring, method-key consistency, and score differentiation all pass on the current files. A CPU validation job is pending to regenerate all score files under the corrected evaluator.
- Left unrelated pre-existing workspace changes outside the verification commit.

## Final Judgment

The workspace is not ready for final `done` until the submitted CPU validation job regenerates `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` under the corrected evaluator. If the corrected cart-pole results still support the additional-setting claim, the milestone can be restored to `core_claim_plus`; otherwise it should remain `core_claim`.

- Milestone: core_claim
- Ready for gym use: partial
- Confidence: medium
- Key limitation: corrected scores are pending regeneration inside the packaged environment.
