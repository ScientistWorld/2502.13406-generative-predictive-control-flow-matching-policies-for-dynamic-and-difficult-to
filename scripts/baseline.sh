#!/bin/bash
# The comparison controller (search-only predictive sampling with the full
# 128-rollout budget) is fixed by the evaluator and is reported in every score
# file under each experiment's "_baselines" block.  It needs no training.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

bash scripts/evaluate.sh checkpoints scoring/scores.json
python - <<'PY'
import json
s = json.load(open("scoring/scores.json"))
for exp, data in s["experiments"].items():
    print(exp, json.dumps(data.get("_baselines", {})))
PY
