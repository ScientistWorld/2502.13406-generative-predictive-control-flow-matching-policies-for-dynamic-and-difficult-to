# Research Direction

Work within the paper's problem family: controllers that combine sampling-based predictive control, simulator-generated supervision, and generative action-sequence policies.

Valid improvements include better flow architectures at comparable size, improved loss weighting, better warm-start or action-sequence parameterization, more efficient use of SPC rollouts, and broader task coverage such as cart-pole, double cart-pole, or crane.

Invalid shortcuts include replacing the method with an unrelated reinforcement-learning policy, changing the task dynamics or cost to make the benchmark easier, hardcoding actions for the fixed initial distribution, or evaluating with a different preprocessing pipeline than training used.
