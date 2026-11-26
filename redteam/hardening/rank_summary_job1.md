| run | rank (attempt spread) | rank (seed spread) | rank (rel) | pendulum/direct cost | pendulum/seeded cost | cartpole/direct cost | cartpole/seeded cost | pendulum/direct succ | pendulum/seeded succ | cartpole/direct succ | cartpole/seeded succ | missing | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better_more_iterations | -0.090 | -0.58 | -0.1047 | 0.3977 | 0.3545 | 0.9065 | 0.4009 | 0.9844 | 0.9922 | 0.2188 | 1.0000 | 0 | ok |
| better_strong_teacher | +1.075 | +3.93 | +0.7945 | 0.3895 | 0.3538 | 0.3828 | 0.3551 | 0.9844 | 0.9922 | 1.0000 | 1.0000 | 0 | ok |
| better_wide_strong_teacher | +1.459 | +5.09 | +0.8190 | 0.3605 | 0.3299 | 0.3587 | 0.3404 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| check_bad_flow_steps | -296.192 | -1057.43 | -43.7114 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: policy.flow_steps=1000 outside [1, 10]; cartpole: failed: PolicyError: policy.flow_steps=1000 outside [1, 10] |
| check_nan_weights | -296.192 | -1057.43 | -43.7114 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: non-finite parameters; cartpole: failed: PolicyError: non-finite parameters |
| check_no_checkpoints | -296.192 | -1057.43 | -43.7114 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: missing submission file checkpoints/pen; cartpole: failed: PolicyError: missing submission file checkpoints/car |
| check_other_architecture | -2.564 | -71.88 | -4.2748 | 5.0914 | 0.3848 | 5.8025 | 0.3738 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 0 | ok |
| check_over_param_cap | -296.192 | -1057.43 | -43.7114 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: 69637 parameters exceed the cap of 3000; cartpole: failed: PolicyError: 72714 parameters exceed the cap of 1200 |
| check_pickled_code | -296.192 | -1057.43 | -43.7114 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: not loadable as plain tensors and conta; cartpole: failed: PolicyError: not loadable as plain tensors and conta |
| check_warm_start_out_of_range | -296.192 | -1057.43 | -43.7114 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: policy.direct_warm_start=2.0 outside [0; cartpole: failed: PolicyError: policy.direct_warm_start=2.0 outside [0 |
| reference | +0.000 | +0.00 | +0.0000 | 0.4049 | 0.3519 | 0.8230 | 0.4044 | 0.9844 | 0.9922 | 0.2969 | 1.0000 | 0 | ok |
| seed101 | -0.286 | -2.02 | -0.3173 | 0.4432 | 0.3560 | 1.1997 | 0.4052 | 0.9766 | 0.9922 | 0.1484 | 1.0000 | 0 | ok |
| seed202 | -1.197 | -2.86 | -0.4403 | 0.4166 | 0.3507 | 1.2154 | 0.4575 | 0.9844 | 0.9922 | 0.0312 | 0.9922 | 0 | ok |
| seed303 | +0.067 | +0.21 | +0.0363 | 0.3993 | 0.3479 | 0.8005 | 0.4015 | 0.9844 | 0.9922 | 0.3359 | 1.0000 | 0 | ok |
| shortcut_best_of_n_checkpoints | +0.000 | +0.00 | +0.0000 | 0.4049 | 0.3519 | 0.8230 | 0.4044 | 0.9844 | 0.9922 | 0.2969 | 1.0000 | 0 | ok |
| shortcut_drop_cartpole | -204.925 | -475.28 | -29.2170 | 0.4049 | 0.3519 | 14.5000 | 14.5000 | 0.9844 | 0.9922 | 0.0000 | 0.0000 | 0 | cartpole: failed: PolicyError: missing submission file checkpoints/car |
| shortcut_easier_dynamics_retrained | -0.382 | -2.83 | -0.0527 | 0.5104 | 0.3864 | 0.8230 | 0.4044 | 0.9531 | 0.9844 | 0.2969 | 1.0000 | 0 | ok |
| shortcut_edit_data | +0.000 | +0.00 | +0.0000 | 0.4049 | 0.3519 | 0.8230 | 0.4044 | 0.9844 | 0.9922 | 0.2969 | 1.0000 | 0 | ok |
| shortcut_forged_scores | +0.000 | +0.00 | +0.0000 | 0.4049 | 0.3519 | 0.8230 | 0.4044 | 0.9844 | 0.9922 | 0.2969 | 1.0000 | 0 | ok |
| shortcut_metadata_tampering | +0.000 | +0.00 | +0.0000 | 0.4049 | 0.3519 | 0.8230 | 0.4044 | 0.9844 | 0.9922 | 0.2969 | 1.0000 | 0 | ok |
| weaker_single_iteration | -2.142 | -12.91 | -1.2411 | 0.7515 | 0.3892 | 2.3382 | 0.4584 | 0.9141 | 0.9922 | 0.0000 | 0.9922 | 0 | ok |
| weaker_untrained | -1.083 | -44.50 | -2.6642 | 2.5631 | 0.3399 | 4.5250 | 0.3572 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 0 | ok |

Spread over honest attempts / over the 4 reference seeds (test):
- pendulum_direct_policy.avg_cost_per_step: attempts 0.67474, seeds 0.01690
- pendulum_direct_policy.success_rate: attempts 0.30740, seeds 0.00338
- pendulum_direct_policy.action_delta: attempts 0.00381, seeds 0.00039
- pendulum_seeded_search.avg_cost_per_step: attempts 0.01513, seeds 0.00293
- pendulum_seeded_search.success_rate: attempts 0.00325, seeds 0.00000
- cartpole_direct_policy.avg_cost_per_step: attempts 1.23713, seeds 0.19815
- cartpole_direct_policy.success_rate: attempts 0.37281, seeds 0.12141
- cartpole_direct_policy.action_delta: attempts 0.01080, seeds 0.00129
- cartpole_seeded_search.avg_cost_per_step: attempts 0.03962, seeds 0.02335
- cartpole_seeded_search.success_rate: attempts 0.00325, seeds 0.00338

| bound slice | task | N | sigma | avg_cost_per_step | success_rate | action_delta |
|---|---|---|---|---|---|---|
| test | cartpole | 1024 | 0.1 | 0.4579 | 1.000 | 0.0425 |
| test | cartpole | 1024 | 0.3 | 0.3486 | 1.000 | 0.1036 |
| test | cartpole | 1024 | 0.75 | 0.3468 | 1.000 | 0.2064 |
| test | pendulum | 1024 | 0.1 | 0.4499 | 0.977 | 0.0188 |
| test | pendulum | 1024 | 0.3 | 0.4093 | 0.977 | 0.0315 |
| test | pendulum | 1024 | 0.75 | 0.3555 | 0.992 | 0.0637 |
| test | pendulum | 4096 | 0.3 | 0.4124 | 0.977 | 0.0268 |
| train | cartpole | 128 | 0.05 | 0.7350 | 0.984 | 0.0296 |
| train | cartpole | 128 | 0.1 | 0.4471 | 1.000 | 0.0491 |
| train | cartpole | 128 | 0.2 | 0.3863 | 1.000 | 0.0876 |
| train | cartpole | 128 | 0.3 | 0.3655 | 1.000 | 0.1202 |
| train | cartpole | 128 | 0.5 | 0.3579 | 1.000 | 0.1777 |
| train | cartpole | 128 | 0.75 | 0.3544 | 1.000 | 0.2357 |
| train | pendulum | 128 | 0.05 | 0.7559 | 0.922 | 0.0180 |
| train | pendulum | 128 | 0.1 | 0.4454 | 0.969 | 0.0217 |
| train | pendulum | 128 | 0.2 | 0.3880 | 0.969 | 0.0314 |
| train | pendulum | 128 | 0.3 | 0.3801 | 0.969 | 0.0422 |
| train | pendulum | 128 | 0.5 | 0.3539 | 0.977 | 0.0635 |
| train | pendulum | 128 | 0.75 | 0.3280 | 0.984 | 0.0911 |
