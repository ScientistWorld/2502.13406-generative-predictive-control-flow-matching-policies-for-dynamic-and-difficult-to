#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-checkpoints}"
OUTPUT="${2:-scoring/scores.json}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [ -d "$INPUT" ]; then
  PENDULUM_CKPT="$INPUT/gpc_pendulum.pt"
  CARTPOLE_CKPT="$INPUT/gpc_cartpole.pt"
else
  PENDULUM_CKPT="$INPUT"
  CARTPOLE_CKPT=""
fi

PARTS=()
if [ -f "$PENDULUM_CKPT" ]; then
  python eval/evaluate_pendulum.py --checkpoint "$PENDULUM_CKPT" --output "$TMP_DIR/pendulum.json"
  PARTS+=("$TMP_DIR/pendulum.json")
fi
if [ -n "$CARTPOLE_CKPT" ] && [ -f "$CARTPOLE_CKPT" ]; then
  python eval/evaluate_cartpole.py --checkpoint "$CARTPOLE_CKPT" --output "$TMP_DIR/cartpole.json"
  PARTS+=("$TMP_DIR/cartpole.json")
fi
if [ "${#PARTS[@]}" -eq 0 ]; then
  echo "No evaluable checkpoints found in $INPUT" >&2
  exit 1
fi

python eval/merge_scores.py --output "$OUTPUT" "${PARTS[@]}"
