#!/bin/bash
# Compute job for ResearchGym train/test evaluation.
# Runs frozen checkpoint scoring only; no training or method changes.

set -e

cd /home/user

rm -f scoring/scores_train.json scoring/scores_test.json
python validate.py --reference-only

bash scripts/evaluate_train.sh /home/user/checkpoints scoring/scores_train.json
bash scripts/evaluate_test.sh /home/user/checkpoints scoring/scores_test.json

python validate.py --reference-only
