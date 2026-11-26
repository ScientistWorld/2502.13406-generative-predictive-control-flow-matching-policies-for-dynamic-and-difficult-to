# Overview

This workspace is a research gym built from "Generative Predictive Control: Flow Matching Policies for Dynamic, Difficult-to-Demonstrate Tasks" (Kurtz & Burdick). It has two clean-room simulated tasks that follow the paper's pendulum and cart-pole examples: torque-limited pendulum swing-up, and cart-pole swing-up on a limited track.

A submission is one small conditional flow network per task, saved in `checkpoints/`. The evaluator (`eval/`) runs it in a 50 Hz closed loop in two ways and scores the average task cost, the final balance rate, and action smoothness:

- **Direct**: the network alone, with no online simulation.
- **Policy-seeded search**: the network provides half of the candidates of a fixed online planner.
  - Ranked at 16 rollouts per step.
  - Also reported at 32 and 128 rollouts.

`briefing/problem.md` describes the tasks and `briefing/evaluation.md` describes the submission format and the measurement.

The reference submission was trained with the paper's method (`method/gpc.py`, run via `scripts/method.sh`), using the paper's Table III settings with one change: 64 search samples per step when generating training targets, instead of 8.
