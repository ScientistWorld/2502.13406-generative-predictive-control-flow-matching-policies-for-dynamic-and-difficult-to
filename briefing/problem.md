# Problem Definition

Learn controllers for two fast, underactuated swing-up tasks that are easy to simulate but hard to demonstrate. Control runs as a 50 Hz receding-horizon feedback loop. At every step the controller outputs a short action plan, represented as zero-order-hold knots, and only the first action is applied before replanning. No demonstrations are provided. Training data must come from the simulator.

Both tasks use normalized actions in `[-1, 1]` and define the pole angle `theta` so that `theta = pi` is upright (the unstable target) and `theta = 0` hangs down.

## Pendulum swing-up

- Physics: 1 kg, 1 m uniform rod about a pivot, gravity 9.81. The torque limit is +-2 N m, so the pendulum cannot lift itself straight up and must pump energy.
- Observation (3): `[sin(theta), cos(theta), theta_dot]`.
- Plan: 5 knots over a 0.5 s horizon (one knot per 0.1 s).
- Initial states: `theta` uniform on the full circle and `theta_dot` uniform in `[-8, 8]` rad/s.
- Cost per step: `2 - 2 cos(theta - pi) + 0.01 theta_dot^2 + 0.001 u^2`.

## Cart-pole swing-up

- Physics: a 1 kg cart on a +-1.8 m track (hard end stops), pushed by up to +-10 N, carries an unactuated 0.1 kg, 1 m pole.
- Observation (5): `[sin(theta), cos(theta), x, x_dot, theta_dot]`.
- Plan: 10 knots over a 1.0 s horizon.
- Initial states: pole angle uniform on the full circle, cart position uniform in `[-1.8, 1.8]` m, and both velocities uniform in `[-2, 2]`.
- Cost per step: `2 - 2 cos(theta - pi) + x^2 + 0.01 (x_dot^2 + theta_dot^2) + 0.01 u^2`.

The simulators for training are in `data/pendulum_task.py` and `data/cartpole_task.py`. These include the finite-horizon rollout cost used for planning, which adds a terminal term to the per-step cost. The scored evaluation uses its own private copy of the same physics and costs, so editing `data/` changes nothing about scoring.

A controller is judged in closed loop over ten-second episodes from the randomized initial states, in two deployment modes:

1. **Direct**: the learned policy alone at 50 Hz, with no online simulation.
2. **Policy-seeded search**: the policy supplies half of the candidate plans for a small, fixed online-search budget of 16 rollouts per step.

Lower average cost per step is better. The pole should end up balanced, and directly deployed actions should not jitter.
