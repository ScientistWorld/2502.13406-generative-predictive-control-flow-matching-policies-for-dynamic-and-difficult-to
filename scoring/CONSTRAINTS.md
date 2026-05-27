# Constraints

Future methods should use the same pendulum dynamics, initial-state distribution, observation definition, action limits, 0.5 second horizon, five planning knots, and 50 Hz closed-loop evaluation.

Do not improve scores by increasing the horizon, using a larger action representation, changing the cost, widening the initial-state distribution only for baselines, or evaluating on easier initial states.

For learned controllers in `pendulum_policy_performance_scaled`, keep the parameter count near the reproduced pendulum scale of 1,541 parameters unless the experiment explicitly studies scaling. Hybrid controllers may use the allowed online search budget, but they must report the same evaluation metrics.

For cart-pole experiments, keep the same observation definition, action limits, 1.0 second horizon, ten planning knots, and 50 Hz closed-loop evaluation. Learned policies should stay near the paper's cart-pole MLP scale of 5,898 parameters unless model scaling is the explicit study variable.
