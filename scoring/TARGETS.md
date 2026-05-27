# Scoring Targets

## pendulum_policy_performance_scaled

Compare SPC, direct GPC, and GPC+ on randomized pendulum swing-up rollouts using the clean-room cost scale. Optimize lower `avg_cost_per_step` while keeping the policy size and control frequency constraints fixed.

## pendulum_warm_start_scaled

Compare direct GPC with `alpha = 0` and full warm-starting `alpha = 1`. Optimize lower cost and lower `action_delta`; the target tests temporal consistency, not just task completion.

## pendulum_training_stability_scaled

Track whether iterative data collection and supervised flow fitting improve generated target quality over training iterations. Optimize lower last-iteration target cost and final flow loss.

## crane_domain_randomization

Paper reference target for risk-aware domain randomization. This first pendulum reproduction does not run the crane experiment, but the numeric Table I target is included for future expansion.
