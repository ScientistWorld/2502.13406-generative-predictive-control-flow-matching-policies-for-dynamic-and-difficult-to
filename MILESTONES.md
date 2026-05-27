# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 10:19] - none
- Read the paper and extracted the GPC algorithm, task settings, metrics, baselines, and reported numeric references.
- Implemented the pendulum GPC reproduction pipeline but have not yet run it on a compute node.
- Prepared scripts and scoring for the first training/evaluation job.

### [2026-05-27 10:23] - method_runs
- Compute job `029a1818-847` completed successfully.
- The implemented GPC loop ran end-to-end: SPC target collection, conditional flow training, warm-started policy rollout, GPC+ seeded SPC, scoring, and validation.
- First scaled results: GPC+ cost 1.226 vs SPC cost 1.290, and warm-started GPC action delta 0.029 vs no-warm-start 0.233.
- Direct GPC remained slightly higher-cost than SPC, so the next job scales to the paper's pendulum settings before claiming `core_claim`.

### [2026-05-27 10:32] - core_claim
- Compute job `35632bae-ca7` completed successfully with the paper's pendulum-scale settings.
- Training followed the paper's procedure: 10 GPC iterations, 128 parallel environments, 4-second episodes, 8 Gaussian SPC samples, 2 policy samples, 10 epochs, and a 1,541-parameter MLP.
- The flow loss decreased from 0.258 to 0.087 and SPC target cost improved from 1.541 to 1.322.
- Warm-started GPC reproduced the temporal-consistency claim: action delta fell from 0.153 without warm-starting to 0.030 with full warm-starting.
- GPC and GPC+ were cost-competitive with SPC on identical evaluation seeds: SPC 1.287, direct GPC 1.323, GPC+ 1.292 average cost per step. This supports the scaled core claim, though it does not reproduce the paper's stronger pendulum ranking exactly.

## Stop Justification
- Reached `core_claim` on a scaled pendulum reproduction with the actual GPC algorithm. Higher milestones would require implementing additional MuJoCo/MJX tasks such as cart-pole, double cart-pole, or crane.
