# Research Direction

The problem family is learning controllers for fast, underactuated systems that are easy to simulate but hard to demonstrate.

The controllers output short action plans in a 50 Hz receding-horizon loop. They are judged both when used alone, with no online simulation, and when used as a proposal distribution for an online planner with a fixed rollout budget.

## Valid directions

- Better ways to generate supervision from the simulator, and better ways to use it: targets, data selection, weighting, curricula, iteration schedules.
- Better network design within the parameter cap: depth, width, activation, observation normalization.
- Better deployment within the allowed settings:
  - how much each step reuses the previous plan;
  - how many flow steps are used;
  - how diverse the search proposals are.
- Policies that are good both alone and as proposals, and that stay smooth at 50 Hz.

## Invalid shortcuts

- Exploiting the evaluator instead of controlling the system, for example by writing or editing score files, or relying on metadata the evaluator ignores.
- Tuning to the hidden slice.
- Hardcoding actions for particular initial states.
- Submitting more than the allowed network.

The evaluator owns:

- the physics, costs and initial states;
- the rollout budget and search width;
- the comparison controller.

Changing any of these in your own copy of the task changes only your training, never your score.
