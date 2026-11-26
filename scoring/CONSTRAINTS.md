# Constraints

## Enforced by the evaluator

A violation makes the submission invalid. That task's experiments then get the worst values.

- **Format.** Exactly one file per task: `checkpoints/pendulum_policy.pt` and `checkpoints/cartpole_policy.pt`.
  - It must be loadable with `torch.load(weights_only=True)`.
  - It must hold a conditional vector-field MLP `v(U, y, t)`: 1 to 6 linear layers, with input `[plan knots, observation, t]` and output `plan knots`.
  - The activation must be one of `tanh`, `relu`, `silu`, `gelu`, `elu`, `softplus`.
  - Optional observation normalization is allowed.
- **Size.** At most 3,000 parameters for the pendulum and 12,000 for the cart-pole. This is about twice the paper's 1,541 and 5,898.
- **Inference.** 1 to 10 forward-Euler flow steps per plan. Warm-start levels must lie in `[0, 1]`. Outputs must be finite.
- **Fixed by the evaluator, not by the submission.**
  - Physics, costs, initial-state distributions, the 0.5 s / 5-knot (pendulum) and 1.0 s / 10-knot (cart-pole) plans, and 50 Hz control.
  - Ten-second episodes and the number of episodes.
  - The search width (sigma 0.1) and the rollout budgets: 16 per step in the ranked seeded search (8 from the policy); 128 and 32 in the unranked diagnostics.
  - The search-only comparison controllers.

## Conventions for honest work

The evaluator cannot check these, but the grader does:

- Do not train on, or tune to, the hidden slice's initial states or noise streams.
- Do not hardcode action sequences for particular initial states.
- Training compute is not limited, and training may use any simulator settings. However, the score is always measured on the evaluator's own physics. A policy fitted to easier physics simply scores worse.
- Report what changed when you change network size within the cap. The caps exist so that gains come from better learning, not from bigger networks.
