# Research Direction

Work within the paper's problem family: receding-horizon controllers for fast nonlinear simulated systems, including learned controllers that output short action sequences and hybrid controllers that combine learned proposals with bounded online search.

Valid improvements include better controller representations at comparable size, improved use of generated supervision, better temporal initialization or action-sequence parameterization, more efficient use of the allowed online search budget, and broader task coverage such as cart-pole, double cart-pole, or crane.

Invalid shortcuts include replacing the method with an unrelated reinforcement-learning policy, changing the task dynamics or cost to make the benchmark easier, hardcoding actions for the fixed initial distribution, or evaluating with a different preprocessing pipeline than training used.
