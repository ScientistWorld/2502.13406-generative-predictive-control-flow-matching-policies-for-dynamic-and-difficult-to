# Experiments

## pendulum_policy_performance_scaled

This experiment asks whether a learned action-sequence generator can control a fast nonlinear system and whether adding inference-time sampling improves performance. It compares a sampling controller, a direct learned policy, and a hybrid learned-plus-sampling controller.

## pendulum_warm_start_scaled

This experiment asks whether reusing the previous action sequence improves temporal consistency in a high-rate feedback loop. It compares direct policy execution with and without full warm-starting.

## pendulum_training_stability_scaled

This experiment checks whether repeated data-collection and fitting cycles produce better policy samples over time. It records the first and last target quality and the final supervised training loss.

## cartpole_policy_performance_scaled

This experiment asks whether the learned action-sequence generator transfers beyond pendulum to a higher-dimensional balancing system. It compares a sampling controller, direct learned policy execution, and a learned-plus-sampling hybrid.
Because the clean-room simulator does not share the paper's MuJoCo/MJX cost units, the primary score calibrates the clean-room SPC baseline to the paper's SPC bar and reports raw costs separately.

## cartpole_warm_start_scaled

This experiment asks whether reusing the previous cart-pole action sequence improves temporal consistency in a high-rate feedback loop. It compares direct policy execution with and without full warm-starting.
The primary score is the cost ratio to no-warm-start execution, which preserves the warm-start comparison while avoiding absolute cost-unit mismatch.
