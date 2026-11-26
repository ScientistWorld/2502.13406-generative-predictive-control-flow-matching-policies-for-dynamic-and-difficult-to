#!/bin/bash
# Train the paper's method (GPC, Algorithm 1) on both tasks with the Table III
# settings and write the two submission files the evaluator scores:
#   checkpoints/pendulum_policy.pt, checkpoints/cartpole_policy.pt
# Then score them on the visible train slice (scoring/scores.json).
#
# Usage:
#   bash scripts/method.sh            # both tasks
#   GPC_TASK=pendulum bash scripts/method.sh

set -e

cd /home/user
mkdir -p checkpoints

TASK="${GPC_TASK:-all}"

if [ "$TASK" = "all" ] || [ "$TASK" = "pendulum" ]; then
  python method/gpc.py --task pendulum \
    --output checkpoints/pendulum_policy.pt \
    --metrics checkpoints/pendulum_policy_metrics.json
fi

if [ "$TASK" = "all" ] || [ "$TASK" = "cartpole" ]; then
  python method/gpc.py --task cartpole \
    --output checkpoints/cartpole_policy.pt \
    --metrics checkpoints/cartpole_policy_metrics.json
fi

bash scripts/evaluate.sh
