# Scoring Targets

## pendulum_policy_performance_scaled

Compare pure search, direct learned control, and hybrid learned-plus-search control on randomized pendulum swing-up rollouts using the clean-room cost scale. Optimize lower `avg_cost_per_step` while keeping the controller size and control frequency constraints fixed.

## pendulum_warm_start_scaled

Compare direct learned control with and without temporal initialization from the previous action sequence. Optimize lower cost and lower `action_delta`; the target tests temporal consistency, not just task completion.

## pendulum_training_stability_scaled

Track whether repeated data collection and fitting produce controller artifacts that remain accurate on held-out pendulum states. Optimize lower held-out final fit error; checkpoint-history target costs and legacy unsplit fit error are reported as diagnostics because they are not split-specific.

## cartpole_policy_performance_scaled

Compare pure search, direct learned control, and hybrid learned-plus-search control on randomized cart-pole balancing rollouts using the clean-room cart-pole dynamics. Optimize lower `cost_ratio_to_spc`, computed against the same-slice search baseline, while keeping the controller size and control frequency constraints fixed. The raw clean-room cost and historical plotted-scale cost are reported only as diagnostics.

## cartpole_warm_start_scaled

Compare direct cart-pole controller execution with and without temporal initialization from the previous action sequence. Optimize lower `relative_cost_to_no_warm_start` and lower `action_delta`; the target tests whether high-rate feedback remains temporally consistent without depending on absolute simulator cost units.
