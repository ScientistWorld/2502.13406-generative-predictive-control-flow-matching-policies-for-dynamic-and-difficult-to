# Experiments

All experiments score one submitted network per task in a 50 Hz closed loop:

- 128 ten-second episodes from the task's randomized initial states.
- Physics, costs, initial states, noise streams and rollout budgets are fixed by the evaluator.

Each experiment has a single ranked row.

## pendulum_direct_policy (weight 0.20)

Can a compact learned controller, used on its own at high rate, swing up and balance a torque-limited pendulum from any initial state? The submission's plan is applied each step without any online simulation.

The experiment measures:

- control cost per step (primary);
- how often the pendulum ends balanced;
- how much the applied action jumps between consecutive steps.

A fast feedback loop must stay smooth to be usable, so the smoothness metric is a constraint that cost gains should not break.

## cartpole_direct_policy (weight 0.45)

The same question on a harder, higher-dimensional task: swinging up and balancing an unactuated pole on a cart with a limited track, from any configuration.

## cartpole_seeded_search_16 (weight 0.35)

When an online planner may simulate only 16 candidate plans per control step, how much does a learned proposal distribution improve it? Half of the candidates come from the submission. The rest are the current plan and small random perturbations of it.

The experiment measures control cost per step (primary) and how often the pole ends balanced. The same planner with all 16 rollouts spent on random perturbations is reported as context.

## Reported but not ranked (`_diagnostics`)

The same planner with larger budgets is reported but not ranked:

- cart-pole with 128 and 32 rollouts;
- pendulum with 128, 32 and 16 rollouts.

In those settings, candidates that are pure random noise already do as well as learned proposals, so the score cannot tell a better policy from a trivial one.
