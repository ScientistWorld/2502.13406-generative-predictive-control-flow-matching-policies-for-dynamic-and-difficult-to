#!/bin/bash
# Compute job for corrected realized-cost validation.
# Regenerates method artifacts when checkpoints are missing, then scores the
# standalone, train, and held-out test slices used by the reusable benchmark.

set -e

cd /home/user

rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
python validate.py --reference-only

if [ ! -f checkpoints/gpc_pendulum.pt ] || [ ! -f checkpoints/gpc_cartpole.pt ]; then
  bash scripts/method.sh
fi

bash scripts/evaluate.sh /home/user/checkpoints scoring/scores.json
bash scripts/evaluate_train.sh /home/user/checkpoints scoring/scores_train.json
bash scripts/evaluate_test.sh /home/user/checkpoints scoring/scores_test.json

python validate.py --compare
