# Evaluation

Run `bash scripts/evaluate.sh` after a method has written `checkpoints/gpc_pendulum_metrics.json`. The evaluator is method-agnostic: it only reads the artifact and writes `scoring/scores.json`.

Primary metric:

- `avg_cost_per_step`: lower is better. This is the average finite-horizon pendulum cost under randomized closed-loop rollouts.

Additional metrics:

- `success_rate`: fraction of rollouts ending near upright with low angular velocity.
- `action_delta`: mean absolute change between consecutive applied actions, lower is smoother.
- `num_params`: policy parameter count constraint for learned methods.
- `control_hz`: closed-loop control frequency constraint from the paper setup.

The first reproduction target is the pendulum policy-performance comparison: SPC, direct GPC, and GPC+. A second target compares direct GPC with and without full warm-starting. A third target records whether the iterative training loop improves the quality of generated SPC targets.
