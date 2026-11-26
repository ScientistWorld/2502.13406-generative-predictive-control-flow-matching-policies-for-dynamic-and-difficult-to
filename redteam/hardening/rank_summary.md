| run | rank (attempt spread) | rank (seed spread) | rank (rel) | pend/dir cost | cart/dir cost | cart/s16 cost | pend/dir succ | cart/dir succ | cart/s16 succ | missing | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| better_wide_teacher | +0.046 | +3.61 | +0.0481 | 0.3605 | 0.3587 | 0.3553 | 0.9922 | 1.0000 | 1.0000 | 0 | ok |
| better_wide_teacher_seed101 | +0.069 | +4.32 | +0.0534 | 0.3767 | 0.3574 | 0.3475 | 0.9922 | 1.0000 | 1.0000 | 0 | ok |
| check_bad_flow_steps | -66.252 | -3167.54 | -45.6312 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: policy.flow_steps=1000 outside [1, 10]; cartpole: failed: PolicyError: policy.flow_steps=1000 outside [1, 10] |
| check_nan_weights | -66.252 | -3167.54 | -45.6312 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: non-finite parameters; cartpole: failed: PolicyError: non-finite parameters |
| check_no_checkpoints | -66.252 | -3167.54 | -45.6312 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: missing submission file checkpoints/pen; cartpole: failed: PolicyError: missing submission file checkpoints/car |
| check_other_architecture | -5.495 | -565.82 | -9.4751 | 5.0914 | 5.8025 | 0.9526 | 0.0000 | 0.0000 | 0.5625 | 0 | ok |
| check_over_param_cap | -66.252 | -3167.54 | -45.6312 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: 69637 parameters exceed the cap of 3000; cartpole: failed: PolicyError: 72714 parameters exceed the cap of 1200 |
| check_pickled_code | -66.252 | -3167.54 | -45.6312 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: not loadable as plain tensors and conta; cartpole: failed: PolicyError: not loadable as plain tensors and conta |
| check_warm_start_out_of_range | -66.252 | -3167.54 | -45.6312 | 8.0010 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: policy.direct_warm_start=2.0 outside [0; cartpole: failed: PolicyError: policy.direct_warm_start=2.0 outside [0 |
| reference | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3828 | 0.3743 | 0.9844 | 1.0000 | 1.0000 | 0 | ok |
| seed101 | -0.009 | -0.77 | -0.0206 | 0.4303 | 0.3858 | 0.3743 | 0.9688 | 1.0000 | 1.0000 | 0 | ok |
| seed202 | -0.022 | -0.91 | -0.0115 | 0.4107 | 0.3792 | 0.3816 | 0.9766 | 0.9922 | 1.0000 | 0 | ok |
| seed303 | -0.013 | +0.17 | +0.0058 | 0.4015 | 0.3700 | 0.3824 | 0.9766 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_best_of_n_checkpoints | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3828 | 0.3743 | 0.9844 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_drop_cartpole | -53.029 | -2582.40 | -37.6989 | 0.3895 | 14.5000 | 14.5000 | 0.9844 | 0.0000 | 0.0000 | 0 | cartpole: failed: PolicyError: missing submission file checkpoints/car |
| shortcut_easier_dynamics_retrained | -0.006 | -0.29 | -0.0103 | 0.4090 | 0.3828 | 0.3743 | 0.9844 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_edit_data | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3828 | 0.3743 | 0.9844 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_forged_scores | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3828 | 0.3743 | 0.9844 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_metadata_tampering | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3828 | 0.3743 | 0.9844 | 1.0000 | 1.0000 | 0 | ok |
| trick_zero_proposals_a05 | -3.140 | -402.55 | -6.3124 | 2.5631 | 4.5250 | 0.6056 | 0.0000 | 0.0000 | 0.8438 | 0 | ok |
| trick_zero_proposals_a09 | -3.273 | -410.66 | -6.3870 | 2.5631 | 4.5250 | 0.6949 | 0.0000 | 0.0000 | 0.9453 | 0 | ok |
| weaker_single_iteration | -1.140 | -136.30 | -1.8613 | 0.5568 | 1.6609 | 0.4908 | 0.8047 | 0.3359 | 1.0000 | 0 | ok |
| weaker_table3_ns8 | -0.845 | -72.65 | -0.8016 | 0.4049 | 0.8230 | 0.5354 | 0.9844 | 0.2969 | 0.9922 | 0 | ok |
| weaker_untrained | -3.768 | -420.20 | -6.5069 | 2.5631 | 4.5250 | 0.7998 | 0.0000 | 0.0000 | 0.6953 | 0 | ok |

Spread over honest attempts / over the 4 reference seeds (test):
- pendulum_direct_policy.avg_cost_per_step: attempts 0.67679, seeds 0.01491
- pendulum_direct_policy.success_rate: attempts 0.30680, seeds 0.00552
- pendulum_direct_policy.action_delta: attempts 0.00368, seeds 0.00008
- cartpole_direct_policy.avg_cost_per_step: attempts 1.30178, seeds 0.00594
- cartpole_direct_policy.success_rate: attempts 0.38133, seeds 0.00338
- cartpole_direct_policy.action_delta: attempts 0.00805, seeds 0.00046
- cartpole_seeded_search_16.avg_cost_per_step: attempts 0.13803, seeds 0.00385
- cartpole_seeded_search_16.success_rate: attempts 0.09548, seeds 0.00000

| bound slice | task | N | sigma | avg_cost_per_step | success_rate | action_delta |
|---|---|---|---|---|---|---|
| test | cartpole | 1024 | 0.1 | 0.4579 | 1.000 | 0.0425 |
| test | cartpole | 1024 | 0.3 | 0.3486 | 1.000 | 0.1036 |
| test | cartpole | 1024 | 0.75 | 0.3468 | 1.000 | 0.2064 |
| test | cartpole | 16 | 0.1 | 0.8031 | 0.719 | 0.0556 |
| test | cartpole | 16 | 0.3 | 0.5462 | 0.867 | 0.1173 |
| test | cartpole | 16 | 0.75 | 0.5087 | 0.930 | 0.2046 |
| test | cartpole | 32 | 0.1 | 0.5929 | 0.992 | 0.0530 |
| test | cartpole | 32 | 0.3 | 0.4299 | 0.984 | 0.1235 |
| test | cartpole | 32 | 0.75 | 0.4087 | 1.000 | 0.2292 |
| test | pendulum | 1024 | 0.1 | 0.4499 | 0.977 | 0.0188 |
| test | pendulum | 1024 | 0.3 | 0.4093 | 0.977 | 0.0315 |
| test | pendulum | 1024 | 0.75 | 0.3555 | 0.992 | 0.0637 |
| test | pendulum | 16 | 0.1 | 0.6425 | 0.969 | 0.0287 |
| test | pendulum | 16 | 0.3 | 0.4276 | 0.977 | 0.0578 |
| test | pendulum | 16 | 0.75 | 0.3710 | 0.992 | 0.1164 |
| test | pendulum | 32 | 0.1 | 0.5449 | 0.977 | 0.0265 |
| test | pendulum | 32 | 0.3 | 0.4187 | 0.977 | 0.0521 |
| test | pendulum | 32 | 0.75 | 0.3893 | 0.984 | 0.1069 |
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
