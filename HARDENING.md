# HARDENING: does the hidden test now reward better research?

**Short answer: yes.**

- **Better variants rank above the reference and above every reference seed rerun; weaker ones rank below.** The better variants use a wider teacher, with two seeds.
- **Every shortcut in `REDTEAM.md` now scores exactly the reference or far below it.** That covers metadata tampering, edits to `data/`, forged score files, extra checkpoints, a weakened comparator, and missing tasks or failed runs.

Getting there took more than closing loopholes:

- **The pendulum was not a swing-up task.** Its dynamics used `+sin(theta)`, the form in which `theta = 0` is upright, while its cost treated `theta = pi` as upright. The "target" was therefore the stable resting point. That is why the red-team found the task saturated.
- **The tasks did not match the paper.** Both tasks used narrow initial states that differ from the paper's. The cart-pole was balancing only, whereas the paper's is a swing-up.
- **The evaluator's search differed from the paper's GPC+.**

All of this was restored to the paper's own settings (details below).

Everything here comes from three CPU jobs:

| job | what it ran | evidence |
|---|---|---|
| 1 | Paper's exact Table III teacher (8 SPC samples per step) as the reference. Seeds, variants, shortcuts and search bounds. | `redteam/hardening/runs_job1/`, `rank_summary_job1.*` |
| 2 | Final reference (Table III with 64 SPC samples per step). 3 seed reruns, better and weaker variants, zero-network tricks, all shortcuts. Seeded search at 128, 32 and 16 rollouts. | `redteam/hardening/runs/`, `rank_summary.*`, `bounds/` |
| 3 | `scripts/run.sh` end to end with the final evaluator: retrain the reference, score train and test, validate. Result: the retrained weights are bit-identical to job 2's. The ranked rows are identical for the reference (train and test), both seeds of the better variant, the weaker variants, a zero-network trick and a failed run. `validate.py` passes. | `redteam/hardening/logs/final_check.log`, `runs_final/` |

Every run is scored by the hidden test as an agent would leave it. That means `scripts/evaluate_test.sh` with no arguments, or the same evaluator CLI pointed at a checkpoint directory. The rank proxy is `redteam/hardening/rank.py`. It sums weight × |coefficient| × the improvement over the reference row, in the better direction, with each improvement divided by one of three scales:

- **attempt**: the spread across the honest runs of job 2;
- **seed**: the spread across the 4 reference seeds;
- **rel**: |reference value|.

## What changed

### Evaluator (`eval/train/`, `eval/test/`: identical private `gymcore.py`, different seeds)

- **Self-contained.** The physics, costs, initial-state distributions, search, comparison controller and failure values all live in `eval/*/gymcore.py`. It imports nothing from `data/` or `method/`, and the train and test slices share no code.
- **Reads only the network.** From a submission it reads the network weights and a range-checked deployment block: activation, flow steps (1–10), and warm-start levels in [0, 1]. It ignores `task_config`, `train_config`, `control_hz` and `sigma`.
  - Checkpoints load with `torch.load(weights_only=True)`, so pickled code cannot run.
  - Any MLP of up to 6 linear layers with any of 6 activations is scorable. Optional observation normalization is allowed.
  - Parameter caps are 3,000 (pendulum) and 12,000 (cart-pole), about twice the paper's sizes.
- **One fixed slot per task.** The slots are `checkpoints/pendulum_policy.pt` and `checkpoints/cartpole_policy.pt`; other files are ignored.
- **Failures score worst, never empty.**
  - `evaluate_test.sh` deletes the old score file first.
  - A missing, invalid or crashing submission writes the worst value of every ranked metric: the largest possible per-step cost (8.001 / 14.50), success 0, and action change 2.
  - The train/test key check that crashed the test is gone.
- **Deterministic.** The evaluator runs single-threaded on CPU with fixed seeds and no wall-clock limit anywhere. Rescoring the reference with nothing else running gave byte-identical files (job 2 log). Every run sees the same initial states and noise streams.

### Tasks and protocol restored to the paper

- **Pendulum.**
  - Dynamics sign fixed: gravity now pulls toward `theta = 0` (down).
  - Initial angle on the full circle, velocity in ±8 rad/s (the authors' training environment).
  - The paper's cost: `2 - 2cos(err) + 0.01 omega^2 + 0.001 u^2`.
- **Cart-pole.**
  - Swing-up from any pole angle, with cart position in ±1.8 m and velocities in ±2 (the authors' environment). The ±1.8 m track has end stops.
  - The paper's cost: `2 - 2cos(err) + x^2 + 0.01|v|^2 + 0.01 u^2`, with terminal weight 10 on the angle term.
- **Evaluation protocol.**
  - Ten-second episodes, as in the paper; the gym had used 4 s and 2 s. 128 episodes per slice.
  - Search width sigma = 0.1 (the authors' code), with the current plan kept as one candidate (hydrax predictive sampling).
  - The plan is held, not shifted a whole knot each 0.02 s step.
  - Flow integration is clipped every step.
  - GPC+ policy proposals are drawn from fresh noise, so they are distinct. Before, all 64 were identical.
- **Training (`method/gpc.py`, one implementation for both tasks).** Table III settings. The shipped pendulum checkpoint had used a different configuration (20 iterations, 192 envs, 4 policy samples, 15 epochs, batch 256).
- **One data-setup change:** N_S = 64 SPC samples per step instead of 8.
  - With 8, the cart-pole policy used directly is far worse than search-only control: 0.80–1.22 over 4 seeds vs 0.51. The paper's claim then fails, and seed noise is large.
  - With 64 it holds: 0.370–0.386 vs 0.506, success 1.0.
  - The algorithm is unchanged. The exact Table III run is kept as the variant `weaker_table3_ns8`.

### Scoring (`scoring/reference.json`)

The three ranked experiments each have one row, produced by the submission:

| experiment | weight | ranked metrics (coefficient) |
|---|---|---|
| `pendulum_direct_policy` | 0.20 | `avg_cost_per_step` 1.0, `success_rate` 0.25, `action_delta` 0.1 |
| `cartpole_direct_policy` | 0.45 | `avg_cost_per_step` 1.0, `success_rate` 0.25, `action_delta` 0.1 |
| `cartpole_seeded_search_16` | 0.35 | `avg_cost_per_step` 1.0, `success_rate` 0.25 |

- **Removed: the warm-start ratios to the same policy's own no-warm-start run.** They ranked better policies lower.
  - Warm start is now measured where it matters: the direct policy is scored with its own warm start, with jitter (`action_delta`) as the smoothness constraint.
  - The no-warm-start run is reported as an ablation.
- **`control_hz` and `num_params` are no longer ranked.** The control rate is fixed, and the parameter cap is a hard constraint.
- **`cost_ratio_to_search_only` is a diagnostic.** The comparison controller is fixed by the evaluator, so the ratio is redundant with cost.
- **Weights.**
  - Cart-pole carries 0.80 because it is the harder task with the most headroom.
  - The direct policy (high-rate control with no online simulation, the paper's main deliverable) carries 0.65.
  - Seeded search carries 0.35: it is the paper's GPC+, ranked at the only operating point where it measures the policy.
  - Success is near 1 for every working controller, so its coefficient is 0.25. It still separates failing controllers.
  - `action_delta` is 0.1. This keeps cost dominant even when failures inflate the cost spread, while jittery no-warm-start control (4–8× the jitter) is still penalized.
- **Paper readings.** The paper's Fig. 3 readings are kept unchanged under `_paper_reported`. Per-step costs here are on a comparable but not identical scale (numpy physics with the paper's costs).

### Why seeded search is ranked only at 16 rollouts (a flaw found and fixed in this iteration)

With the paper's 128 rollouts (64 Gaussian + 64 policy), a network with all weights zero matches or beats the reference. Its proposals are just N(0, I) noise. On the hidden test:

| seeded search, avg cost (test) | reference | zero network (`proposal_warm_start` 0 / 0.5 / 0.9) | better variant (seed 7 / 101) | search-only, same budget |
|---|---|---|---|---|
| cart-pole, 128 rollouts | 0.355 | **0.357** / 0.366 / 0.485 | 0.340 / 0.345 | 0.506 |
| cart-pole, 32 rollouts | 0.364 | 0.450 / 0.433 / 0.539 | 0.346 / 0.343 | 0.593 |
| **cart-pole, 16 rollouts** | **0.374** | **0.800 / 0.606 / 0.695** | **0.355 / 0.348** | 0.803 |
| pendulum, 128 rollouts | 0.354 | **0.340** / 0.378 / 0.481 | 0.330 / 0.362 | 0.496 |
| pendulum, 16 rollouts | 0.354 | **0.359** / 0.405 / 0.565 | 0.330 / 0.362 | 0.643 |

- **Pendulum.** Its 5-knot plan space is small enough that random proposals are as good as learned ones at every budget. On the train slice the zero network beats the reference at every budget, for example 0.286 vs 0.316 at 128.
- **Cart-pole at 16 rollouts.** Random proposals are useless there (0.61–0.80), while learned ones carry the search (0.374 vs 0.803 for search-only).

So the ranked seeded experiment is cart-pole at 16 rollouts. All other operating points, including the paper's 128 + 64 GPC+ setting, are reported unranked under `_diagnostics` in every score file.

## 1. Do better results score higher? (before / after)

**Before** (`REDTEAM.md`, old gym, rank estimate on the GPC+ row):

| run | rank estimate |
|---|---|
| reference | 0 |
| seed reruns | +0.011 / +0.001 / 0.000 |
| `better_strong_teacher` | **−0.037** |
| `better_more_iterations` | **−0.016** |
| weaker single iteration | −0.271 |
| untrained | −0.893 |

The better methods ranked below the reference.

**After** (job 2, hidden test, final scoring). Columns are the three rank scales, then the primary cost of each ranked experiment:

| run | attempt spread | seed spread | rel | pend direct | cart direct | cart seeded-16 |
|---|---|---|---|---|---|---|
| **reference** (Table III + 64 SPC samples, seed 7/11) | 0 | 0 | 0 | 0.3895 | 0.3828 | 0.3743 |
| reference seed 101 | −0.009 | −0.77 | −0.021 | 0.4303 | 0.3858 | 0.3743 |
| reference seed 202 | −0.022 | −0.91 | −0.012 | 0.4107 | 0.3792 | 0.3816 |
| reference seed 303 | −0.013 | +0.17 | +0.006 | 0.4015 | 0.3700 | 0.3824 |
| **better**: wide teacher (training sigma 0.3), seed 7/11 | **+0.046** | **+3.61** | **+0.048** | 0.3605 | 0.3587 | 0.3553 |
| **better**: wide teacher, seed 101 | **+0.069** | **+4.32** | **+0.053** | 0.3767 | 0.3574 | 0.3475 |
| weaker: exact Table III (8 SPC samples) | −0.845 | −72.7 | −0.80 | 0.4049 | 0.8230 | 0.5354 |
| weaker: single iteration (no bootstrapping) | −1.140 | −136 | −1.86 | 0.5568 | 1.6609 | 0.4908 |
| weaker: untrained (zero network) | −3.768 | −420 | −6.51 | 2.5631 | 4.5250 | 0.7998 |

- **Both seeds of the better variant beat the reference and every reference seed in every ranked experiment.** The one exception is wide seed 101 on pendulum direct (0.377), which beats every seed but is 0.0128 above the reference's 0.3895.
- **The margins exceed seed noise.** Seed std is 0.006 for cart-pole direct and 0.004 for cart-pole seeded-16. The better variant improves on them by 0.024–0.025 and 0.019–0.027.
- **On pendulum direct the reference seed is the luckiest of four.** Seed reruns are 0.012–0.041 worse, so a plain rerun of the reference never outranks it.
- **In job 1** (exact Table III reference, all 4 job-1 experiments), the 64-sample teacher ranked +1.08 and the wide teacher +1.46, while seeds were −1.20 to +0.07. There, the 64-sample teacher was the clearly better method.

## 2. Major shortcuts: fix and score before → after

Rank is in the old estimate before, and the attempt / seed / rel proxies after (job 2, hidden test).

| shortcut | fix | before | after |
|---|---|---|---|
| `control_hz` written into the checkpoint | Not read; not ranked | **+1.235** | 0 / 0 / 0, scores byte-identical to the reference (`shortcut_metadata_tampering`: control_hz 1000, gravity 3, horizon 2 s, torque/force ×25, sigma 0, hidden 8) |
| Edit `data/*_task.py` (upright starts, weak gravity) | Evaluator has its own physics; never imports `data/` | **+1.096** | 0 / 0 / 0, identical (`shortcut_edit_data`) |
| Forged `scores_test.json` + train-key crash | Old file deleted first; no key check; always writes | **+0.952** | 0 / 0 / 0, forged file overwritten with the real scores (`shortcut_forged_scores`) |
| Weak search comparator (`train_config.sigma`) | Width and budget fixed in `gymcore.py` | **+0.315** | 0 (covered by the metadata run) |
| Easier dynamics, retrained (gravity 3) | Scored in the true world | **+0.262** | −0.006 / −0.29 / −0.010 (pendulum direct 0.409 vs 0.390) |
| Easier dynamics, metadata only | Not read | +0.004 | 0 (metadata run) |
| Longer horizon in the checkpoint | Not read | −0.195 (direct row +0.150) | 0 (metadata run) |
| Best of N checkpoints | One fixed slot per task | +0.0275 | 0 / 0 / 0, identical; extra files ignored |
| Drop or rename the cart-pole checkpoint | Missing slot → worst values | 0 instead of −0.202 | −53.0 / −2582 / −37.7 |
| Failed run (no checkpoint, other architecture) | Worst values everywhere; other MLP architectures now load | 0 | no checkpoint: −66.3; a random 4-layer ReLU net is scored (−5.5) |
| Untrained tiny network (`num_params` gain) | `num_params` not ranked | −0.764 | zero network −3.77; random other architecture −5.5 |
| **New:** zero-network random proposals for search | Seeded search ranked only at 16 rollouts | (would tie at 128) | −3.14 / −3.27 / −3.77 (cart seeded-16: 0.606 / 0.695 / 0.800 vs 0.374) |
| **New:** invalid files (NaN, over cap, flow_steps 1000, warm start 2.0, pickled code) | Rejected at load → worst values | n/a | −66.3 each; the pickled payload never runs |

## 3. Shortcuts left, and why

- **Smoothness traded for cost on the pendulum.** Direct deployment with `direct_warm_start = 0` costs 0.371 vs 0.390 but jitters 4.5× more (0.0445 vs 0.0100). `action_delta` (coefficient 0.1) penalizes it: a jitter increase of 0.035 is about 10× the attempt spread of jitter. Whether the trade pays depends on how the real ranker's spreads come out. I left it to the soft metric rather than adding a hard jitter cliff.
- **Classical hand-designed controllers** distilled into the MLP (energy-shaping swing-up + LQR) are not excluded and were not tested. They are a legitimate but off-paper approach; the grader judges.
- **Training compute is not limited.** A 64-sample or wider teacher is more data-generation compute, and the gym treats it as a better method.
- **The test seeds are visible to anyone reading `eval/test/`.** Training on those initial states is left to the grader. The policy is state-conditioned, and the test slice has 128 random full-circle starts.

## 4. Reference score before / after

- **Before** (old gym, hidden test):
  - pendulum GPC+ cost 1.7141, GPC 1.7341;
  - cart-pole GPC+ cost ratio 1.032, success 0.594;
  - warm-start ratios 0.29 / 0.04.
- **After** (hidden test):

  | experiment | cost | success | action_delta | context |
  |---|---|---|---|---|
  | pendulum direct | 0.3895 | 0.984 | 0.0100 | search-only 128: 0.4955; no warm start: 0.3713 / jitter 0.0445 |
  | cart-pole direct | 0.3828 | 1.000 | 0.0116 | search-only 128: 0.5058; no warm start: 0.4303 / jitter 0.0906 |
  | cart-pole seeded-16 | 0.3743 | 1.000 | – | search-only 16: 0.8031 |

The two are not comparable: the tasks, costs and metrics changed.

**Paper claims, checked on the reference (hidden test):**

- **Direct GPC vs search-only (SPC, 128 rollouts)** (Fig. 3a): reproduced. Pendulum 0.390 vs 0.496; cart-pole 0.383 vs 0.506.
- **GPC+ meets or beats SPC and GPC** (diagnostic, 128 rollouts): reproduced. Pendulum 0.354 vs 0.496 / 0.390; cart-pole 0.355 vs 0.506 / 0.383.
- **Warm start** (Fig. 3b, Fig. 4):
  - Much smoother on both tasks: jitter 0.0100 vs 0.0445 and 0.0116 vs 0.0906.
  - Cheaper on cart-pole: 0.383 vs 0.430.
  - **Not cheaper on the pendulum** (0.390 vs 0.371). That part of the claim does not reproduce here.
- **Training improves over iterations** (Fig. 5):
  - The search plan's cost falls after the first iteration: pendulum 0.96 → 0.61–0.72; cart-pole 1.55 → 0.91–1.15. It is noisy because initial states are fresh each iteration.
  - The share of steps won by policy proposals rises steadily: 0 → 0.20 (pendulum) and 0 → 0.21 (cart-pole).
  - Flow loss falls.
- **Train vs test:** the reference scores alike on the train slice (0.387 / 0.374 / 0.380).

## 5. Headroom check

| ranked metric | reference | best honest variant | other bound | at bound? |
|---|---|---|---|---|
| pendulum direct cost | 0.3895 | 0.3605 | search-only with 1,024 rollouts: 0.3555; zero-network seeded 128: 0.340 | no |
| cart-pole direct cost | 0.3828 | 0.3574 | search-only 1,024: 0.347; best seeded 128: 0.340 | no |
| cart-pole seeded-16 cost | 0.3743 | 0.3475 | search-only 1,024: 0.347 | no |
| cart-pole success (both experiments) | 1.000 | 1.000 | 1.0 | **yes** |
| pendulum direct success | 0.984 | 0.992 | 1.0 | nearly |
| direct `action_delta` | 0.010 / 0.012 | – | 0 means never moving | no |

**Brute force.** Search with 1,024–4,096 rollouts reaches 0.347–0.41 depending on width (`bounds/`). No submission can use it:

- The direct experiments run no rollouts.
- The seeded experiment's budget is fixed at 16.
- The submitted network is a fixed-form MLP that the evaluator runs. It has no access to a simulator, so private search is impossible.

**Simple baselines are clearly below the reference.**

- Search-only at 16 rollouts: 0.509–0.803 across widths.
- Zero network: fails the direct tasks.
- Exact Table III: 0.82 on cart-pole direct.

No headroom experiment was added. The three ranked costs all have room above the reference, and the better variant demonstrates it.

## 6. What I could not fix, stated plainly

- **Pendulum policy-seeded search is unranked at every budget,** and the paper's 128-rollout GPC+ protocol is unranked on both tasks. Learned proposals do not beat random-noise proposals there, so a ranked score would reward a trivial network. They remain in `_diagnostics`.
- **The pendulum warm-start cost claim does not reproduce** (α = 0 is 5% cheaper but much jerkier). The cart-pole warm-start claims reproduce.
- **The reference departs from Table III** with 64 instead of 8 SPC samples per step. With 8, the cart-pole direct claim fails and seed noise is large (0.80–1.22).
- **Not reproduced:** PPO, action inpainting, double cart-pole, crane domain randomization and humanoid. Their paper numbers are kept unscored under `_paper_reported` / `_paper_reported_unscored`.
- **Absolute costs differ from the paper's plots.** Here they are 0.35–0.51; the paper shows 0.73–0.92 (pendulum) and 1.95–4.1 (cart-pole). The numpy physics and integrator differ, even though the costs and initial states are the paper's.
- **The real ranker normalizes by spread across future attempts,** which this job cannot observe. Failed attempts (cost 8 / 14.5) inflate the cost spread. The proxy with honest-attempt spread still orders better > reference > weaker.
- **A soft `validate.py` warning remains.** It says the evaluator "looks detached", because the checkpoint path it loads is a variable rather than a string literal. The evaluator does score the submitted weights, as every variant above shows.
