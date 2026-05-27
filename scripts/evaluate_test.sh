#!/bin/bash
# Held-out test-slice evaluator for final method scoring.
#
# Mirrors scripts/evaluate.sh's argument contract:
#   ./scripts/evaluate_test.sh [checkpoint_or_directory] [output_json]
#
# Defaults enumerate checkpoint artifacts from checkpoints/ and write
# scoring/scores_test.json. The test evaluator uses eval/test/ and checks
# scoring/scores_train.json when present so the method entries match.

set -e

cd /home/user

INPUT="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores_test.json}"

python eval/test/evaluate.py \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --train-scores scoring/scores_train.json \
  --pendulum-episodes "${EVAL_TEST_PENDULUM_EPISODES:-64}" \
  --pendulum-steps "${EVAL_TEST_PENDULUM_STEPS:-200}" \
  --pendulum-flow-examples "${EVAL_TEST_PENDULUM_FLOW_EXAMPLES:-512}" \
  --cartpole-episodes "${EVAL_TEST_CARTPOLE_EPISODES:-64}" \
  --cartpole-steps "${EVAL_TEST_CARTPOLE_STEPS:-100}"
