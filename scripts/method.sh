#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/gpc_pendulum.py \
  --output checkpoints/gpc_pendulum.pt \
  --metrics checkpoints/gpc_pendulum_metrics.json

bash scripts/evaluate.sh checkpoints/gpc_pendulum_metrics.json scoring/scores.json
