# Evaluation

## What you submit

One file per task in `checkpoints/`:

- `checkpoints/pendulum_policy.pt`
- `checkpoints/cartpole_policy.pt`

The evaluator scores exactly these two files. Other files in `checkpoints/` are ignored. If a slot is missing, or its file is invalid, both of that task's experiments get the worst value of every metric.

Each file is a `torch.save`d dict that must load with `torch.load(..., weights_only=True)`, so it may contain only tensors and plain containers. Two keys are read:

- `model_state`: a conditional vector-field network `v(U, y, t)`, written as a plain MLP state dict.
  - Linear layers are named `net.{i}.weight` / `net.{i}.bias`. They are applied in increasing `i`, with the chosen activation between consecutive layers and none after the last.
  - Input is the concatenation `[U (knots), y (observation), t (1)]`. Output is a velocity for the plan (`knots` values).
  - There may be 1 to 6 linear layers.
  - Optional `obs_norm.mean` / `obs_norm.std` tensors (observation size) normalize `y` before it enters the network.
  - Parameter caps: 3,000 for the pendulum and 12,000 for the cart-pole. The paper-scale networks have 1,541 and 5,898.
- `policy` (optional): a deployment block. Out-of-range values make the submission invalid.
  - `activation`: one of `tanh`, `relu`, `silu`, `gelu`, `elu`, `softplus`. Default `tanh`.
  - `flow_steps`: 1 to 10. Default 10.
  - `direct_warm_start` (alpha, in `[0, 1]`): used for direct deployment. Default 1.0.
  - `proposal_warm_start` (alpha, in `[0, 1]`): used for search proposals. Default 0.0.

Everything else in the file is ignored, including any task, training or configuration metadata. Physics, costs, horizon, control rate, search width and budget are fixed by the evaluator.

## How a plan is produced from the network

Given the previous plan `U_prev` (zeros at the start of an episode) and the observation `y`:

1. Start from `U_0 = alpha * U_prev + (1 - alpha) * eps`, where `eps ~ N(0, I)`.
2. Integrate `U <- clip(U + dt * v(U, y, t), -1, 1)` with forward Euler, `t = 0, dt, ..., 1 - dt` and `dt = 1 / flow_steps`.
3. The result is the new plan. Its first knot is applied for one 0.02 s step.

## Experiments

There are four scored experiments. Each has one scored row, produced by your submission.

| experiment | row | what runs |
|---|---|---|
| `pendulum_direct_policy` | `direct_policy` | The plan comes straight from the network every step (alpha = `direct_warm_start`). No online rollouts. |
| `pendulum_seeded_search` | `policy_seeded_search` | Online search with 128 rollouts per step: the current plan, 63 Gaussian perturbations of it (sigma 0.1), and 64 plans sampled from the network (alpha = `proposal_warm_start`). The lowest-cost plan wins. |
| `cartpole_direct_policy` | `direct_policy` | as above, cart-pole |
| `cartpole_seeded_search` | `policy_seeded_search` | as above, cart-pole |

Search rollouts score a plan with the task's finite-horizon cost: the per-step cost plus a terminal term. Terminal weights are 1 for the pendulum and 10 on the angle term for the cart-pole.

All controllers see the same initial states and noise streams (paired comparison). Each slice has 128 ten-second episodes per task. The visible slice is `eval/train/`; the hidden slice uses different initial states.

## Metrics

| metric | direction | scored in |
|---|---|---|
| `avg_cost_per_step` | lower | all four (primary) |
| `success_rate` | higher | all four |
| `action_delta` | lower | direct experiments |
| `cost_ratio_to_search_only` | lower | diagnostic only |
| `num_params` | lower | diagnostic only (the cap is enforced) |

- `avg_cost_per_step`: the task's per-step running cost of the applied actions, averaged over all steps and episodes.
- `success_rate`: fraction of episodes in which the pole stays within 0.3 rad of upright for the entire final second.
- `action_delta`: mean absolute change of the applied action between consecutive steps.
- `cost_ratio_to_search_only`: `avg_cost_per_step` relative to the evaluator's search-only controller (128 Gaussian rollouts) on the same episodes.

A failed or missing submission gets:

- `avg_cost_per_step` = the largest per-step cost the task allows: 8.001 for the pendulum and 14.50 for the cart-pole.
- `success_rate` = 0.
- `action_delta` = 2.

Each experiment also reports context that does not depend on the submission's score:

- `_baselines.search_only_128`: the fixed search-only controller.
- `_ablations.direct_policy_no_warm_start`: the direct policy run with alpha = 0.

## Commands

```bash
bash scripts/evaluate.sh              # visible slice -> scoring/scores.json
bash scripts/evaluate_train.sh        # visible slice -> scoring/scores_train.json
bash scripts/evaluate_test.sh         # hidden slice  -> scoring/scores_test.json
```

The evaluator never trains, never imports `method/` or `data/`, and recomputes every number from closed-loop rollouts. It runs single-threaded on CPU and is deterministic.
