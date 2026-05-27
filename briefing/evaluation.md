# Evaluation

Run `bash scripts/evaluate.sh` after a method has written a pendulum checkpoint, or run `python eval/evaluate_cartpole.py --checkpoint checkpoints/gpc_cartpole.pt --output scoring/scores_cartpole.json` for the cart-pole expansion. The evaluators are method-agnostic: they only read checkpoint artifacts and write scoring JSON.

Primary metric:

- `avg_cost_per_step`: lower is better. This is the average finite-horizon task cost under randomized closed-loop rollouts.

Additional metrics:

- `success_rate`: fraction of rollouts ending near upright with low angular velocity.
- `action_delta`: mean absolute change between consecutive applied actions, lower is smoother.
- `num_params`: policy parameter count constraint for learned methods.
- `control_hz`: closed-loop control frequency constraint from the paper setup.

The first reproduction target is the pendulum policy-performance comparison: SPC, direct GPC, and GPC+. A second target compares direct GPC with and without full warm-starting. A third target records whether the iterative training loop improves the quality of generated SPC targets.

The cart-pole expansion repeats the policy-performance and warm-start comparisons on the higher-dimensional balancing task. The cart-pole paper reference values are approximate readings from Fig. 3 because the paper provides those costs graphically rather than in a numeric table.
