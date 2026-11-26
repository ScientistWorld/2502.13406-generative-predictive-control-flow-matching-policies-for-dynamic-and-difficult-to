| run | rank (attempt spread) | rank (seed spread) | rank (rel) | pend/dir cost | pend/s128 cost | pend/s32 cost | pend/s16 cost | cart/dir cost | cart/s128 cost | cart/s32 cost | cart/s16 cost | pend/dir succ | pend/s128 succ | pend/s32 succ | pend/s16 succ | cart/dir succ | cart/s128 succ | cart/s32 succ | cart/s16 succ | missing | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better_wide_teacher | +0.438 | +3.35 | +0.0390 | 0.3605 | 0.3299 | 0.3291 | 0.3298 | 0.3587 | 0.3404 | 0.3460 | 0.3553 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| better_wide_teacher_seed101 | -0.038 | +2.57 | +0.0279 | 0.3767 | 0.3619 | 0.3648 | 0.3619 | 0.3574 | 0.3449 | 0.3432 | 0.3475 | 0.9922 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| check_bad_flow_steps | -233.885 | -3683.14 | -53.4795 | 8.0010 | 8.0010 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: policy.flow_steps=1000 outside [1, 10]; cartpole: failed: PolicyError: policy.flow_steps=1000 outside [1, 10] |
| check_nan_weights | -233.885 | -3683.14 | -53.4795 | 8.0010 | 8.0010 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: non-finite parameters; cartpole: failed: PolicyError: non-finite parameters |
| check_no_checkpoints | -233.885 | -3683.14 | -53.4795 | 8.0010 | 8.0010 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: missing submission file checkpoints/pen; cartpole: failed: PolicyError: missing submission file checkpoints/car |
| check_other_architecture | -4.738 | -508.41 | -8.4072 | 5.0914 | 0.3848 | 0.3957 | 0.4026 | 5.8025 | 0.3738 | 0.4967 | 0.9526 | 0.0000 | 1.0000 | 1.0000 | 0.9922 | 0.0000 | 1.0000 | 0.9297 | 0.5625 | 0 | ok |
| check_over_param_cap | -233.885 | -3683.14 | -53.4795 | 8.0010 | 8.0010 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: 69637 parameters exceed the cap of 3000; cartpole: failed: PolicyError: 72714 parameters exceed the cap of 1200 |
| check_pickled_code | -233.885 | -3683.14 | -53.4795 | 8.0010 | 8.0010 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: not loadable as plain tensors and conta; cartpole: failed: PolicyError: not loadable as plain tensors and conta |
| check_warm_start_out_of_range | -233.885 | -3683.14 | -53.4795 | 8.0010 | 8.0010 | 8.0010 | 8.0010 | 14.5000 | 14.5000 | 14.5000 | 14.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | pendulum: failed: PolicyError: policy.direct_warm_start=2.0 outside [0; cartpole: failed: PolicyError: policy.direct_warm_start=2.0 outside [0 |
| reference | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3538 | 0.3587 | 0.3538 | 0.3828 | 0.3551 | 0.3638 | 0.3743 | 0.9844 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| seed101 | +0.154 | -0.48 | -0.0134 | 0.4303 | 0.3430 | 0.3445 | 0.3433 | 0.3858 | 0.3562 | 0.3703 | 0.3743 | 0.9688 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| seed202 | -0.019 | -0.76 | -0.0068 | 0.4107 | 0.3540 | 0.3535 | 0.3560 | 0.3792 | 0.3640 | 0.3636 | 0.3816 | 0.9766 | 0.9922 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| seed303 | +0.099 | +0.93 | +0.0163 | 0.4015 | 0.3485 | 0.3523 | 0.3447 | 0.3700 | 0.3579 | 0.3627 | 0.3824 | 0.9766 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_best_of_n_checkpoints | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3538 | 0.3587 | 0.3538 | 0.3828 | 0.3551 | 0.3638 | 0.3743 | 0.9844 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_drop_cartpole | -99.264 | -2395.06 | -38.3467 | 0.3895 | 0.3538 | 0.3587 | 0.3538 | 14.5000 | 14.5000 | 14.5000 | 14.5000 | 0.9844 | 0.9922 | 0.9922 | 0.9922 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | cartpole: failed: PolicyError: missing submission file checkpoints/car |
| shortcut_easier_dynamics_retrained | -0.027 | -0.37 | -0.0114 | 0.4090 | 0.3513 | 0.3570 | 0.3638 | 0.3828 | 0.3551 | 0.3638 | 0.3743 | 0.9844 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_edit_data | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3538 | 0.3587 | 0.3538 | 0.3828 | 0.3551 | 0.3638 | 0.3743 | 0.9844 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_forged_scores | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3538 | 0.3587 | 0.3538 | 0.3828 | 0.3551 | 0.3638 | 0.3743 | 0.9844 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| shortcut_metadata_tampering | +0.000 | +0.00 | +0.0000 | 0.3895 | 0.3538 | 0.3587 | 0.3538 | 0.3828 | 0.3551 | 0.3638 | 0.3743 | 0.9844 | 0.9922 | 0.9922 | 0.9922 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| trick_zero_proposals_a05 | -3.119 | -377.12 | -5.6553 | 2.5631 | 0.3775 | 0.3830 | 0.4050 | 4.5250 | 0.3657 | 0.4327 | 0.6056 | 0.0000 | 0.9922 | 0.9922 | 0.9844 | 0.0000 | 1.0000 | 1.0000 | 0.8438 | 0 | ok |
| trick_zero_proposals_a09 | -5.451 | -388.55 | -5.7799 | 2.5631 | 0.4809 | 0.4891 | 0.5646 | 4.5250 | 0.4854 | 0.5386 | 0.6949 | 0.0000 | 0.9688 | 0.9766 | 0.9688 | 0.0000 | 1.0000 | 1.0000 | 0.9453 | 0 | ok |
| weaker_single_iteration | -1.572 | -141.46 | -1.7734 | 0.5568 | 0.3506 | 0.3671 | 0.3659 | 1.6609 | 0.4380 | 0.4406 | 0.4908 | 0.8047 | 0.9922 | 0.9922 | 0.9922 | 0.3359 | 1.0000 | 1.0000 | 1.0000 | 0 | ok |
| weaker_table3_ns8 | -1.106 | -81.01 | -0.7632 | 0.4049 | 0.3519 | 0.3568 | 0.3707 | 0.8230 | 0.4044 | 0.4755 | 0.5354 | 0.9844 | 0.9922 | 0.9922 | 0.9844 | 0.2969 | 1.0000 | 1.0000 | 0.9922 | 0 | ok |
| weaker_untrained | -2.712 | -380.32 | -5.6830 | 2.5631 | 0.3399 | 0.3578 | 0.3586 | 4.5250 | 0.3572 | 0.4502 | 0.7998 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.9688 | 0.6953 | 0 | ok |

Spread over honest attempts / over the 4 reference seeds (test):
- pendulum_direct_policy.avg_cost_per_step: attempts 0.67679, seeds 0.01491
- pendulum_direct_policy.success_rate: attempts 0.30680, seeds 0.00552
- pendulum_direct_policy.action_delta: attempts 0.00368, seeds 0.00008
- pendulum_seeded_search_128.avg_cost_per_step: attempts 0.00885, seeds 0.00452
- pendulum_seeded_search_32.avg_cost_per_step: attempts 0.01076, seeds 0.00506
- pendulum_seeded_search_16.avg_cost_per_step: attempts 0.01200, seeds 0.00556
- cartpole_direct_policy.avg_cost_per_step: attempts 1.30178, seeds 0.00594
- cartpole_direct_policy.success_rate: attempts 0.38133, seeds 0.00338
- cartpole_direct_policy.action_delta: attempts 0.00805, seeds 0.00046
- cartpole_seeded_search_128.avg_cost_per_step: attempts 0.02993, seeds 0.00345
- cartpole_seeded_search_32.avg_cost_per_step: attempts 0.04730, seeds 0.00301
- cartpole_seeded_search_16.avg_cost_per_step: attempts 0.13803, seeds 0.00385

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
