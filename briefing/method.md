# Method (reference implementation)

The paper proposes Generative Predictive Control (GPC). It alternates between sampling-based predictive control (SPC) in simulation and supervised conditional flow matching. `method/gpc.py` implements Algorithm 1 with the paper's Table III settings and the authors' code defaults.

## Data collection

128 parallel episodes run per iteration: 4 s for the pendulum, 2 s for the cart-pole. At each control step, predictive sampling evaluates:

- the current mean plan;
- 7 Gaussian perturbations of it (sigma 0.1);
- 2 plans sampled from the current flow policy, starting from fresh noise.

The lowest-cost plan becomes the new mean, and its first action is applied. Every step stores (observation, previous mean, new mean).

## Fitting

The conditional flow-matching loss is
`|| v(t U* + (1-t) U0, y, t) - (U* - U0) ||^2`, with `U0 ~ N(0, I)` and `t ~ U(0, 1)`.

Each sample is weighted by the cosine similarity between the SPC update `U* - U_prev` and the flow direction `U* - U0` (Appendix I, gamma = 2). Training uses Adam with lr 1e-3 and batch 128, for 10 epochs (pendulum) or 100 epochs (cart-pole), on all data collected so far.

## Iterations

There are 10 iterations. From the second iteration on, the policy's samples bootstrap the sampler.

## Networks

- Pendulum: MLP 9-32-32-5 with tanh (1,541 parameters).
- Cart-pole: MLP 16-64-64-10 with tanh (5,898 parameters).

## Deployment

- **Direct (GPC)**: full warm start (alpha = 1). The flow starts from the previous plan.
- **Seeded search (GPC+)**: 64 policy samples from fresh noise (alpha = 0) are added to 64 Gaussian samples.

Both use 10 Euler steps (ODE step 0.1).
