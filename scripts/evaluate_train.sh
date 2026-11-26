#!/bin/bash
# Visible train-slice evaluator.  Scores the submission in checkpoints/
# (pendulum_policy.pt, cartpole_policy.pt) and writes scoring/scores_train.json.
# Does not train anything and never reads method/ or data/.
#
# Usage:
#   bash scripts/evaluate_train.sh [checkpoint_dir]

set -e

cd /home/user

CKPT_DIR="${1:-checkpoints}"

python eval/train/evaluate.py --input "$CKPT_DIR" --output scoring/scores_train.json
