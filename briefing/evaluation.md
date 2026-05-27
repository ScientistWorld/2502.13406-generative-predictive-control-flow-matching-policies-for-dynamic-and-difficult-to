# Evaluation

Run `bash scripts/evaluate.sh [checkpoint_or_directory] [output_json]` after a controller has written artifacts in the expected checkpoint format. The default input is `checkpoints/`, where the evaluator looks for pendulum and cart-pole controller checkpoints and writes `scoring/scores.json`.

Primary metrics:

- Pendulum uses `avg_cost_per_step`: lower is better. This is the realized one-step task cost averaged over randomized closed-loop rollouts, matching the paper's average-cost-per-time-step metric.
- Cart-pole policy performance uses `cost_ratio_to_spc`: lower is better. This compares each controller against the same-slice sampling baseline without relying on identical absolute simulator cost units.
- Cart-pole temporal-consistency performance uses `relative_cost_to_no_warm_start`: lower is better. This compares a temporally initialized controller against the same controller run from an uninitialized action sequence.

Additional metrics:

- `success_rate`: fraction of rollouts ending near upright with low angular velocity.
- `action_delta`: mean absolute change between consecutive applied actions, lower is smoother.
- `raw_cost_per_step`: unnormalized clean-room cart-pole cost, reported for transparency.
- `num_params`: controller parameter-count constraint for parameterized methods.
- `control_hz`: required closed-loop control frequency.

The pendulum policy-performance target compares controller artifacts on the same randomized closed-loop rollout slice. A second pendulum target compares execution with and without temporal initialization, measuring whether carrying state between feedback steps improves cost and smoothness.

The cart-pole expansion repeats the policy-performance and temporal-consistency comparisons on the higher-dimensional balancing task. Cart-pole reference values are approximate readings from the paper figure because those costs are provided graphically rather than in a numeric table.

The evaluator scores submitted artifacts; it does not train a controller. Future methods should preserve the task interface, checkpoint metadata, and action-sequence output contract so the same rollout evaluator can compare them under identical dynamics, costs, initial-state seeds, and controller budgets.
