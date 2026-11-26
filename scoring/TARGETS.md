# Scoring Targets

Every experiment has a single scored row, produced from the submission in `checkpoints/`. Lower cost is better; higher success is better; lower action jitter is better.

## pendulum_direct_policy

- Row: `direct_policy`.
- Scored metrics:
  - `avg_cost_per_step` (primary, coefficient 1.0)
  - `success_rate` (0.5)
  - `action_delta` (0.3; smoothness constraint)
- Diagnostics:
  - `cost_ratio_to_search_only`
  - `num_params`
  - `_ablations.direct_policy_no_warm_start`: the same network started from fresh noise each step.

Paper claims checked against the reference:

- The directly applied policy is on par with or better than the search-only controller.
- Starting each step from the previous plan lowers cost and jitter compared with starting from noise.

## pendulum_seeded_search

- Row: `policy_seeded_search`.
- Scored metrics: `avg_cost_per_step` (primary, 1.0) and `success_rate` (0.5).
- Diagnostics: `action_delta`, `cost_ratio_to_search_only`, `num_params`, and `_baselines.search_only_128`.

Paper claim checked: policy-seeded search meets or beats search-only control at the same 128-rollout budget.

## cartpole_direct_policy

Same metrics and claims as `pendulum_direct_policy`, on cart-pole swing-up.

## cartpole_seeded_search

Same metrics and claim as `pendulum_seeded_search`, on cart-pole swing-up.

## Failure

A missing or invalid submission for a task gets the worst value of every metric in both of that task's experiments:

- the largest possible per-step cost: 8.001 for the pendulum and 14.50 for the cart-pole;
- `success_rate` 0;
- `action_delta` 2.

Invalid means any of the following:

- not loadable as plain tensors;
- wrong shapes;
- over the parameter cap;
- out-of-range deployment settings;
- non-finite outputs.
