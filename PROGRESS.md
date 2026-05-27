# Progress

## What Works

- Read the paper and identified GPC's core components: predictive-sampling SPC targets, conditional flow matching, cosine-weighted loss, warm starts, and GPC+ seeded SPC.
- Implemented a compact pendulum swing-up reproduction preserving the paper's computation in `method/gpc_pendulum.py`.
- Added method-agnostic pendulum dynamics in `data/pendulum_task.py` and artifact-only evaluation in `eval/evaluate_pendulum.py`.
- Added reusable scripts for download, method execution, evaluation, and end-to-end reproduction.
- Compute job `029a1818-847` ran the full pipeline successfully and passed `python validate.py --compare`.

## Results

- First scaled run (`029a1818-847`):
  - SPC: `avg_cost_per_step = 1.290`, `action_delta = 0.183`
  - Direct warm-started GPC: `avg_cost_per_step = 1.340`, `action_delta = 0.029`
  - GPC+: `avg_cost_per_step = 1.226`, `action_delta = 0.050`
  - No-warm-start GPC: `avg_cost_per_step = 1.436`, `action_delta = 0.233`
- Interpretation: the method runs and supports the GPC+ and warm-start components, but direct GPC has not yet matched SPC on cost. A larger run closer to the paper's pendulum settings is prepared.

## Remaining

- Run the scaled pendulum job using the paper's 10 iterations, 128 environments, 4-second collection episodes, 8 SPC samples, 2 policy samples, and 10 epochs.
- Inspect whether direct GPC improves over SPC while preserving the warm-start smoothness advantage.
- If the first job under-trains, increase iterations or policy samples and resubmit.
- Future expansion: reproduce cart-pole/double-cart-pole or the crane domain-randomization experiment.

## Issues

- The paper does not publish exact numeric pendulum bar values in text. `scoring/reference.json` uses approximate values read from Fig. 3 for pendulum cost and exact setup constraints from Tables II-III.
- The first reproduction uses a clean-room NumPy/PyTorch pendulum simulator instead of MuJoCo/MJX to keep the core claim inexpensive and portable.

## Deviations from Paper

- Paper: JAX + MuJoCo MJX data collection and MuJoCo CPU evaluation. This reproduction: NumPy pendulum dynamics and PyTorch flow model. Reason: preserve the algorithmic procedure on the paper's smallest system while avoiding heavyweight simulator setup for the minimum core experiment.
- Paper: pendulum training uses 10 iterations, 128 environments, 8 SPC samples, 2 policy samples, 4 second episodes. The first smoke job used 6 iterations, 64 environments, 16 SPC samples, 4 policy samples, and 2.4 second collection episodes. Reason: initial scaled run to validate the pipeline cheaply. The next job uses the paper's pendulum scale.
