# Overview

This workspace reproduces the core idea of "Generative Predictive Control: Flow Matching Policies for Dynamic, Difficult-to-Demonstrate Tasks" on the paper's smallest benchmark, pendulum swing-up.

The environment generates its own supervision by running predictive-sampling control in simulation, trains a conditional flow-matching policy on the resulting action sequences, and evaluates direct GPC, warm-started GPC, GPC+, and SPC through a reusable scoring interface.
