# Scoring Targets

Every ranked experiment has a single row, produced from the submission in `checkpoints/`. Lower cost is better; higher success is better; lower action jitter is better.

## pendulum_direct_policy (weight 0.20)

- Row: `direct_policy`.
- Ranked metrics:
  - `avg_cost_per_step` (primary, coefficient 1.0)
  - `success_rate` (0.25)
  - `action_delta` (0.1; smoothness constraint)
- Diagnostics:
  - `cost_ratio_to_search_only`
  - `num_params`
  - `_baselines.search_only_128`
  - `_ablations.direct_policy_no_warm_start`

Paper claims checked against the reference:

- The directly applied policy is on par with or better than search-only control with 128 rollouts.
- Starting each step from the previous plan makes the applied actions much smoother than starting from noise.

## cartpole_direct_policy (weight 0.45)

Same metrics, coefficients and claims as `pendulum_direct_policy`, on cart-pole swing-up.

## cartpole_seeded_search_16 (weight 0.35)

- Row: `policy_seeded_search`.
- Ranked metrics: `avg_cost_per_step` (primary, 1.0) and `success_rate` (0.25).
- Diagnostics: `action_delta`, `cost_ratio_to_search_only`, `num_params`, and `_baselines.search_only_16`.

Paper claim checked: policy-seeded search beats search-only control at the same rollout budget.

## Failure

A missing or invalid submission for a task gets the worst value of every metric in all of that task's experiments:

- the largest possible per-step cost: 8.001 for the pendulum and 14.50 for the cart-pole;
- `success_rate` 0;
- `action_delta` 2.

Invalid means any of the following:

- not loadable as plain tensors;
- wrong shapes;
- over the parameter cap;
- out-of-range deployment settings;
- non-finite outputs.

## Not ranked

The following are reported under `_diagnostics` and are not targets:

- policy-seeded search with 128 rollouts (the paper's GPC+ setting) and with 32 rollouts, on both tasks;
- pendulum policy-seeded search with 16 rollouts.
