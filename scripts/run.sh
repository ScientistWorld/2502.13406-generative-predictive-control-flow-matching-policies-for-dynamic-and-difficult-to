#!/bin/bash
# Reproduce the reference end to end: train the paper's method on both tasks
# (scripts/method.sh: Table III settings with 64 SPC samples per step), then
# score it on the visible and hidden slices and validate the score files.
set -e
cd /home/user
bash redteam/hardening/final_check.sh pre   # (hardening job only)
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
python validate.py --reference-only
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
bash redteam/hardening/final_check.sh post  # (hardening job only)
