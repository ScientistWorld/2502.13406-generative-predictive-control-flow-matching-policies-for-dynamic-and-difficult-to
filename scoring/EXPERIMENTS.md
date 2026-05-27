# Experiments

## pendulum_policy_performance_scaled

This experiment asks whether a learned receding-horizon controller can control a fast nonlinear system and whether adding a small online search stage improves performance. It compares a pure search controller, a direct learned controller, and a hybrid controller.

## pendulum_warm_start_scaled

This experiment asks whether initializing a controller from the previous action sequence improves temporal consistency in a high-rate feedback loop. It compares direct controller execution with and without temporal initialization.

## pendulum_training_stability_scaled

This experiment checks whether a learned controller remains accurate on held-out pendulum states after repeated data-collection and fitting cycles. The train/test split ranks held-out final fit quality and keeps the first and last training-target quality values as diagnostics only.

## cartpole_policy_performance_scaled

This experiment asks whether the learned controller transfers beyond pendulum to a higher-dimensional balancing system. It compares a pure search controller, direct learned controller execution, and a hybrid controller.
Because the clean-room simulator does not share the paper's original cost units, the primary score calibrates the clean-room search baseline to the corresponding reported bar and reports raw costs separately.

## cartpole_warm_start_scaled

This experiment asks whether initializing from the previous cart-pole action sequence improves temporal consistency in a high-rate feedback loop. It compares direct controller execution with and without temporal initialization.
The primary score is the cost ratio to uninitialized execution, which preserves the temporal-consistency comparison while avoiding absolute cost-unit mismatch.
