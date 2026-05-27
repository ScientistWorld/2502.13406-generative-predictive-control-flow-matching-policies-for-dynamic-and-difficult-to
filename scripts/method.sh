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
  --iterations "${GPC_ITERATIONS:-10}" \
  --envs "${GPC_ENVS:-128}" \
  --episode-steps "${GPC_EPISODE_STEPS:-200}" \
  --spc-samples "${GPC_SPC_SAMPLES:-8}" \
  --policy-samples "${GPC_POLICY_SAMPLES:-2}" \
  --epochs "${GPC_EPOCHS:-10}" \
  --batch-size "${GPC_BATCH_SIZE:-128}" \
  --output checkpoints/gpc_pendulum.pt \
  --metrics checkpoints/gpc_pendulum_metrics.json

bash scripts/evaluate.sh checkpoints/gpc_pendulum_metrics.json scoring/scores.json
