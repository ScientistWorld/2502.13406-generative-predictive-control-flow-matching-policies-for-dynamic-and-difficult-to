# Problem Definition

Train and evaluate controllers for fast nonlinear balancing tasks under a 50 Hz receding-horizon feedback loop. The core task is torque-limited pendulum swing-up; the expanded task is cart-pole balancing with an actuated cart and unactuated pendulum.

The observable state is `[sin(theta), cos(theta), theta_dot]`. Actions are normalized torques in `[-1, 1]`, mapped to the physical torque limit by the task dynamics. Each controller outputs a short action sequence represented by five zero-order-hold knots over a 0.5 second horizon; only the first action is applied before replanning.

For pendulum, the observable state is `[sin(theta), cos(theta), theta_dot]`. Actions are normalized torques in `[-1, 1]`, mapped to the physical torque limit by the task dynamics. Each controller outputs a short action sequence represented by five zero-order-hold knots over a 0.5 second horizon; only the first action is applied before replanning.

For cart-pole, the observable state is `[sin(theta), cos(theta), x, x_dot, theta_dot]`. Actions are normalized cart forces in `[-1, 1]`. Each controller outputs ten zero-order-hold knots over a 1.0 second horizon; only the first action is applied before replanning.

Success is measured by closed-loop cost per timestep and final upright rate over randomized initial states. Action smoothness is also reported as a constraint metric because the paper emphasizes temporal consistency at high feedback rates.
