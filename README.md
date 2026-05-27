# Overview

This workspace reproduces the core idea of "Generative Predictive Control: Flow Matching Policies for Dynamic, Difficult-to-Demonstrate Tasks" on the paper's smallest benchmark, pendulum swing-up.

The environment generates its own supervision by running predictive-sampling control in simulation, trains a conditional flow-matching policy on the resulting action sequences, and evaluates direct GPC, warm-started GPC, GPC+, and SPC through a reusable scoring interface.

---

# Problem Definition

Train and evaluate a controller for torque-limited pendulum swing-up. The system starts near the stable downward equilibrium and must swing to the upright configuration, then remain balanced under a 50 Hz receding-horizon feedback loop.

The observable state is `[sin(theta), cos(theta), theta_dot]`. Actions are normalized torques in `[-1, 1]`, mapped to the physical torque limit by the task dynamics. Each controller outputs a short action sequence represented by five zero-order-hold knots over a 0.5 second horizon; only the first action is applied before replanning.

Success is measured by closed-loop cost per timestep and final upright rate over randomized initial states. Action smoothness is also reported as a constraint metric because the paper emphasizes temporal consistency at high feedback rates.

---

# Method

The paper proposes Generative Predictive Control (GPC). The method alternates between sampling-based predictive control and supervised conditional flow matching.

For each simulated state, predictive-sampling SPC draws Gaussian action-sequence candidates around the previous horizon, rolls each sequence through the dynamics, and keeps the lowest-cost candidate. These improved action sequences are stored as training targets.

The policy is a conditional flow model. Given a noised action sequence, observation, and flow time `t`, it predicts the vector field from Gaussian noise toward the SPC target action sequence. Training uses the paper's flow-matching loss with cosine-distance weighting between the SPC update direction and the flow target direction.

At deployment, direct GPC integrates the learned vector field to generate the next action sequence. Warm-starting initializes the flow from the previous action sequence instead of pure Gaussian noise, preserving temporal consistency. GPC+ uses flow-generated candidates together with Gaussian candidates inside predictive sampling at inference time.

This reproduction implements the pendulum MLP setting from the paper: observation size 3, 0.5 second horizon, 5 planning knots, 50 Hz control, and a 1,541-parameter MLP flow network.

---

# Evaluation

Run `bash scripts/evaluate.sh` after a method has written `checkpoints/gpc_pendulum_metrics.json`. The evaluator is method-agnostic: it only reads the artifact and writes `scoring/scores.json`.

Primary metric:

- `avg_cost_per_step`: lower is better. This is the average finite-horizon pendulum cost under randomized closed-loop rollouts.

Additional metrics:

- `success_rate`: fraction of rollouts ending near upright with low angular velocity.
- `action_delta`: mean absolute change between consecutive applied actions, lower is smoother.
- `num_params`: policy parameter count constraint for learned methods.
- `control_hz`: closed-loop control frequency constraint from the paper setup.

The first reproduction target is the pendulum policy-performance comparison: SPC, direct GPC, and GPC+. A second target compares direct GPC with and without full warm-starting. A third target records whether the iterative training loop improves the quality of generated SPC targets.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.3h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
