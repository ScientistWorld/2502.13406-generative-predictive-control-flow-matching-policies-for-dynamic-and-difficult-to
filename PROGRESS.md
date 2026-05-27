# Progress

## What Works

- Read the paper and identified GPC's core components: predictive-sampling SPC targets, conditional flow matching, cosine-weighted loss, warm starts, and GPC+ seeded SPC.
- Implemented a compact pendulum swing-up reproduction preserving the paper's computation in `method/gpc_pendulum.py`.
- Added method-agnostic pendulum dynamics in `data/pendulum_task.py` and artifact-only evaluation in `eval/evaluate_pendulum.py`.
- Added reusable scripts for download, method execution, evaluation, and end-to-end reproduction.

## Results

No compute job has completed yet. The next submitted job will train the pendulum GPC policy, run SPC/GPC/GPC+ evaluations, and write `scoring/scores.json`.

## Remaining

- Run the first CPU compute job to verify the full pipeline and obtain scores.
- Inspect whether direct GPC improves over no warm-start and whether GPC+ matches or beats SPC.
- If the first job under-trains, increase iterations or policy samples and resubmit.
- Future expansion: reproduce cart-pole/double-cart-pole or the crane domain-randomization experiment.

## Issues

- The paper does not publish exact numeric pendulum bar values in text. `scoring/reference.json` uses approximate values read from Fig. 3 for pendulum cost and exact setup constraints from Tables II-III.
- The first reproduction uses a clean-room NumPy/PyTorch pendulum simulator instead of MuJoCo/MJX to keep the core claim inexpensive and portable.

## Deviations from Paper

- Paper: JAX + MuJoCo MJX data collection and MuJoCo CPU evaluation. This reproduction: NumPy pendulum dynamics and PyTorch flow model. Reason: preserve the algorithmic procedure on the paper's smallest system while avoiding heavyweight simulator setup for the minimum core experiment.
- Paper: pendulum training uses 10 iterations, 128 environments, 8 SPC samples, 2 policy samples, 4 second episodes. This reproduction's first job uses 6 iterations, 64 environments, 16 SPC samples, 4 policy samples, and 2.4 second collection episodes. Reason: initial scaled run to validate the pipeline within a cheap compute job; the same scripts can scale these arguments upward.
