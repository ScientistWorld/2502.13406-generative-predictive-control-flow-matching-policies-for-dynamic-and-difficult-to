#!/bin/bash
# Score the controllers in a checkpoints directory on the visible slice.
#
# Self-contained: uses only code in eval/train/ (never method/ or data/).
# The submission is one file per task inside the directory:
#   pendulum_policy.pt, cartpole_policy.pt
# (format: briefing/evaluation.md).  Writes scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh [checkpoint_dir] [output_json]

set -e

cd /home/user

CKPT_DIR="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores.json}"

python eval/train/evaluate.py --input "$CKPT_DIR" --output "$OUTPUT"
