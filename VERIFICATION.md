# Verification Report

> **Superseded (hardening iteration, 2026-11-26).** This file describes the gym before hardening. The tasks, evaluator, scoring and reference were rebuilt: see `HARDENING.md`, `briefing/` and `scoring/`.

## Initial Assessment

The workspace started at `core_claim_plus`. The implemented method, checkpoint artifacts, reusable evaluators, train/test scoring files, and milestone log were already present. Static validation passed, but final audit found two score-design issues that required a conservative temporary downgrade to `core_claim` while corrected score files were regenerated.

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
- Job `a5050121-b44` regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` under the corrected evaluator and passed `python validate.py --compare`.
- Left unrelated pre-existing workspace changes outside the verification commit.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run the packaged method and evaluators directly, and from-scratch agents can use the method-agnostic problem, data, evaluation, targets, constraints, and direction documents. The corrected standalone cart-pole score still supports an additional setting, while the held-out cart-pole policy slice is harder and should be treated as a limitation rather than a blocker.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: clean-room dynamics and scaled/ratio metrics replace the original MuJoCo/MJX absolute cost units; held-out cart-pole policy performance is weaker than standalone cart-pole scoring.
