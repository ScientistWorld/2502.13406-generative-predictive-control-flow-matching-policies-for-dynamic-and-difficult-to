# Scoring Targets

## pendulum_policy_performance_scaled

Compare submitted receding-horizon controller artifacts on randomized pendulum swing-up rollouts using the clean-room cost scale. Optimize lower `avg_cost_per_step` while keeping the task, controller size, action representation, and control frequency constraints fixed.

## pendulum_warm_start_scaled

Compare the same pendulum controller artifact with and without temporal initialization from the previous action sequence. Optimize lower cost and lower `action_delta`; the target tests temporal consistency, not just task completion.

## cartpole_policy_performance_scaled

Compare submitted receding-horizon controller artifacts on randomized cart-pole balancing rollouts using the clean-room cart-pole dynamics. Optimize lower `cost_ratio_to_spc`, computed against the same-slice reference controller, while keeping the task, controller size, action representation, and control frequency constraints fixed. The raw clean-room cost and historical plotted-scale cost are reported only as diagnostics.

## cartpole_warm_start_scaled

Compare the same cart-pole controller artifact with and without temporal initialization from the previous action sequence. Optimize lower `relative_cost_to_no_warm_start` and lower `action_delta`; the target tests whether high-rate feedback remains temporally consistent without depending on absolute simulator cost units.
