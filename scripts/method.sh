#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

TASK="${GPC_TASK:-all}"

if [ "$TASK" = "all" ] || [ "$TASK" = "pendulum" ]; then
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
fi

if [ "$TASK" = "all" ] || [ "$TASK" = "cartpole" ]; then
python method/gpc_cartpole.py \
  --resume \
  --iterations "${GPC_CARTPOLE_ITERATIONS:-10}" \
  --envs "${GPC_CARTPOLE_ENVS:-128}" \
  --episode-steps "${GPC_CARTPOLE_EPISODE_STEPS:-100}" \
  --spc-samples "${GPC_CARTPOLE_SPC_SAMPLES:-8}" \
  --policy-samples "${GPC_CARTPOLE_POLICY_SAMPLES:-2}" \
  --epochs "${GPC_CARTPOLE_EPOCHS:-100}" \
  --batch-size "${GPC_CARTPOLE_BATCH_SIZE:-128}" \
  --skip-internal-eval \
  --output checkpoints/gpc_cartpole.pt \
  --metrics checkpoints/gpc_cartpole_metrics.json \
  --resume-state checkpoints/gpc_cartpole_resume.pt
fi

bash scripts/evaluate.sh checkpoints scoring/scores.json
