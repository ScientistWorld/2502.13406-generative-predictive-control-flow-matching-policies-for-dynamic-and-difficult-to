#!/bin/bash
# Hidden test-slice evaluator.  Runs with no arguments: scores the submission
# in checkpoints/ (pendulum_policy.pt, cartpole_policy.pt) on held-out
# initial states and writes scoring/scores_test.json.  The old score file is
# deleted first; a missing or invalid submission is written with the worst
# value of every metric.  Never retrains and never reads method/ or data/.

set -e

cd /home/user

rm -f scoring/scores_test.json
python eval/test/evaluate.py --input checkpoints --output scoring/scores_test.json
