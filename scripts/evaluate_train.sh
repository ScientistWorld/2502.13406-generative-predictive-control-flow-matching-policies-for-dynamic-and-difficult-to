#!/bin/bash
# Visible train-slice evaluator for future method development.
#
# Mirrors scripts/evaluate.sh's argument contract:
#   ./scripts/evaluate_train.sh [checkpoint_or_directory] [output_json]
#
# Defaults enumerate checkpoint artifacts from checkpoints/ and write
# scoring/scores_train.json. This script does not train or modify method code.

set -e

cd /home/user

INPUT="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores_train.json}"

python eval/train/evaluate.py \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --pendulum-episodes "${EVAL_TRAIN_PENDULUM_EPISODES:-64}" \
  --pendulum-steps "${EVAL_TRAIN_PENDULUM_STEPS:-200}" \
  --pendulum-flow-examples "${EVAL_TRAIN_PENDULUM_FLOW_EXAMPLES:-512}" \
  --cartpole-episodes "${EVAL_TRAIN_CARTPOLE_EPISODES:-64}" \
  --cartpole-steps "${EVAL_TRAIN_CARTPOLE_STEPS:-100}"
