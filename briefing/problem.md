# Problem Definition

Train and evaluate a controller for torque-limited pendulum swing-up. The system starts near the stable downward equilibrium and must swing to the upright configuration, then remain balanced under a 50 Hz receding-horizon feedback loop.

The observable state is `[sin(theta), cos(theta), theta_dot]`. Actions are normalized torques in `[-1, 1]`, mapped to the physical torque limit by the task dynamics. Each controller outputs a short action sequence represented by five zero-order-hold knots over a 0.5 second horizon; only the first action is applied before replanning.

Success is measured by closed-loop cost per timestep and final upright rate over randomized initial states. Action smoothness is also reported as a constraint metric because the paper emphasizes temporal consistency at high feedback rates.
