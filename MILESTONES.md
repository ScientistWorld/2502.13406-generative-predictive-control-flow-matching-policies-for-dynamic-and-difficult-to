# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped.
