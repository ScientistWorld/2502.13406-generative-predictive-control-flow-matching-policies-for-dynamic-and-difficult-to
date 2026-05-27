# Scoring Targets

## pendulum_policy_performance_scaled

Compare SPC, direct GPC, and GPC+ on randomized pendulum swing-up rollouts using the clean-room cost scale. Optimize lower `avg_cost_per_step` while keeping the policy size and control frequency constraints fixed.

## pendulum_warm_start_scaled

Compare direct GPC with `alpha = 0` and full warm-starting `alpha = 1`. Optimize lower cost and lower `action_delta`; the target tests temporal consistency, not just task completion.

## pendulum_training_stability_scaled

Track whether iterative data collection and supervised flow fitting improve generated target quality over training iterations. Optimize lower `heldout_final_flow_loss`; checkpoint-history target costs and legacy unsplit flow loss are reported as diagnostics because they are not split-specific.

## cartpole_policy_performance_scaled

Compare SPC, direct GPC, and GPC+ on randomized cart-pole balancing rollouts using the clean-room cart-pole dynamics. Optimize lower `cost_ratio_to_spc`, computed against the same-slice SPC baseline, while keeping the policy size and control frequency constraints fixed. The raw clean-room cost and historical plotted-scale cost are reported only as diagnostics.

## cartpole_warm_start_scaled

Compare direct cart-pole GPC with `alpha = 0` and full warm-starting `alpha = 1`. Optimize lower `relative_cost_to_no_warm_start` and lower `action_delta`; the target tests whether high-rate feedback remains temporally consistent without depending on absolute simulator cost units.
