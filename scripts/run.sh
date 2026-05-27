#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

# Longer pendulum-scale tuning run. This keeps the same algorithm and task, but
# collects more supervised targets and fits the flow field longer than the
# initial smoke runs.
export GPC_ITERATIONS=20
export GPC_ENVS=192
export GPC_EPISODE_STEPS=200
export GPC_SPC_SAMPLES=8
export GPC_POLICY_SAMPLES=4
export GPC_EPOCHS=15
export GPC_BATCH_SIZE=256

bash scripts/reproduce.sh
python validate.py --compare
