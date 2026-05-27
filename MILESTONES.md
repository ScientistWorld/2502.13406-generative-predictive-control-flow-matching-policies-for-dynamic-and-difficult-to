# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 00:00] - none
- Started from an existing partial workspace for arXiv 2502.13406.
- Read the paper markdown and inspected the repository structure.

### [2026-05-27 00:00] - method_runs
- Verified the implementation runs the paper's actual GPC computation on pendulum swing-up: predictive-sampling SPC data collection, conditional flow-matching training, warm-started direct policy sampling, and GPC+ seeded sampling.
- Confirmed `eval/` reads method artifacts and does not import from `method/`.

### [2026-05-27 00:00] - method_runs
- Prior compute jobs completed the end-to-end reproduction and `python validate.py --compare` passes.
- The learned flow policy controls the dynamic system and warm starts substantially reduce action variation.
- GPC+ is currently competitive with predictive-sampling control but has not yet clearly exceeded it, so the stronger core performance claim still needs another run or tuning.

### [2026-05-27 00:00] - core_claim
- Compute job `8c255313-118` completed the longer 20-iteration pendulum GPC run.
- Independent checkpoint-based evaluation reports GPC+ slightly ahead of SPC on average cost (`1.2851` vs `1.2872`) while keeping 100% success and much smoother actions (`0.0314` vs `0.1831`).
- Warm-started direct GPC remains smoother and lower-cost than no-warm-start GPC, supporting the paper's high-frequency temporal-consistency claim on the pendulum setting.
