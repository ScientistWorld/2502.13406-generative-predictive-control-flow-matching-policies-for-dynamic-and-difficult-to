# Experiments

## pendulum_policy_performance_scaled

This experiment asks whether compact receding-horizon controller artifacts can control a fast nonlinear pendulum from randomized initial states. It compares submitted controller variants under the same dynamics, cost, horizon, action limits, evaluation seeds, and controller-size constraints.

## pendulum_warm_start_scaled

This experiment asks whether carrying temporal state between feedback steps improves consistency in a high-rate pendulum control loop. It compares the same controller artifact with and without temporal initialization, using cost and action jitter as outcome metrics.

## cartpole_policy_performance_scaled

This experiment asks whether compact receding-horizon controller artifacts can handle a higher-dimensional cart-pole balancing task. It compares submitted controller variants under the same dynamics, cost, horizon, action limits, evaluation seeds, and controller-size constraints.
Because the clean-room simulator does not share the paper's original cost units, the primary score calibrates the clean-room search baseline to the corresponding reported bar and reports raw costs separately.

## cartpole_warm_start_scaled

This experiment asks whether carrying temporal state between feedback steps improves consistency in a high-rate cart-pole control loop. It compares the same controller artifact with and without temporal initialization, using cost and action jitter as outcome metrics.
The primary score is the cost ratio to uninitialized execution, which preserves the temporal-consistency comparison while avoiding absolute cost-unit mismatch.
