# Overview

This workspace reproduces the core idea of "Generative Predictive Control: Flow Matching Policies for Dynamic, Difficult-to-Demonstrate Tasks" on two clean-room benchmarks: pendulum swing-up and cart-pole balancing.

The environment generates its own supervision by running predictive-sampling control in simulation, trains a conditional flow-matching policy on the resulting action sequences, and evaluates direct GPC, warm-started GPC, GPC+, and SPC through a reusable scoring interface. The final milestone is `core_claim_plus`: the pendulum run supports the core claim, and the corrected cart-pole run supports the same GPC+/warm-start behavior on an additional setting.
