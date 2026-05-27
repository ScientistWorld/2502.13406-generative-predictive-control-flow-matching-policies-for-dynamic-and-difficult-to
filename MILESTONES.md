# Reproduction Milestones

**Current: method_runs**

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
