# Evaluation

Run `bash scripts/evaluate.sh` after a method has written a pendulum checkpoint, or run `python eval/evaluate_cartpole.py --checkpoint checkpoints/gpc_cartpole.pt --output scoring/scores_cartpole.json` for the cart-pole expansion. The evaluators are method-agnostic: they only read checkpoint artifacts and write scoring JSON.

Primary metrics:

- Pendulum uses `avg_cost_per_step`: lower is better. This is the average finite-horizon task cost under randomized closed-loop rollouts.
- Cart-pole policy performance uses `paper_scaled_cost_per_step`: lower is better. This calibrates the clean-room SPC cost to the paper's approximate SPC bar so the reproduced clean-room costs are compared on the same plotted scale.
- Cart-pole warm-starting uses `relative_cost_to_no_warm_start`: lower is better. This compares full warm-starting to the no-warm-start direct GPC variant without relying on identical absolute simulator cost units.

Additional metrics:

- `success_rate`: fraction of rollouts ending near upright with low angular velocity.
- `action_delta`: mean absolute change between consecutive applied actions, lower is smoother.
- `raw_cost_per_step`: unnormalized clean-room cart-pole cost, reported for transparency.
- `num_params`: policy parameter count constraint for learned methods.
- `control_hz`: closed-loop control frequency constraint from the paper setup.

The first reproduction target is the pendulum policy-performance comparison: SPC, direct GPC, and GPC+. A second target compares direct GPC with and without full warm-starting. A third target records whether the iterative training loop improves the quality of generated SPC targets.

The cart-pole expansion repeats the policy-performance and warm-start comparisons on the higher-dimensional balancing task. The cart-pole paper reference values are approximate readings from Fig. 3 because the paper provides those costs graphically rather than in a numeric table.
