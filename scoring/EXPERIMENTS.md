# Experiments

All four experiments score one submitted network per task in a 50 Hz closed loop:

- 128 ten-second episodes from the task's randomized initial states.
- Physics, costs, initial states, noise streams and the online-search budget are fixed by the evaluator.

Each experiment has a single scored row.

## pendulum_direct_policy

Can a compact learned controller, used on its own at high rate, swing up and balance a torque-limited pendulum from any initial state? The submission's plan is applied each step without any online simulation.

The experiment measures:

- control cost per step (primary);
- how often the pendulum ends balanced;
- how much the applied action jumps between consecutive steps.

A fast feedback loop must stay smooth to be usable, so the smoothness metric is a constraint that cost gains should not break.

## pendulum_seeded_search

When an online planner has a fixed budget of 128 simulated rollouts per control step, how much does a learned proposal distribution improve it? Half of the candidates come from the submission and half are local random perturbations of the current plan.

The experiment measures control cost per step (primary) and how often the pendulum ends balanced. The evaluator also reports the same planner with all 128 rollouts spent on random perturbations, as context.

## cartpole_direct_policy

The same question as `pendulum_direct_policy` on a harder, higher-dimensional task: swinging up and balancing an unactuated pole on a cart with a limited track, from any configuration.

This experiment carries the most weight because it is the furthest from solved: direct deployment has substantial headroom here.

## cartpole_seeded_search

The same question as `pendulum_seeded_search` on the cart-pole swing-up task, under the same fixed 128-rollout budget.
