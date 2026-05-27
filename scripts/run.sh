#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

# Check the benchmark definition before regenerating scores. Existing scores
# can be stale after an interrupted expansion run, so the full compare happens
# only after this script has written fresh outputs.
python validate.py --reference-only

python method/gpc_cartpole.py \
  --iterations "${CARTPOLE_GPC_ITERATIONS:-10}" \
  --envs "${CARTPOLE_GPC_ENVS:-128}" \
  --episode-steps "${CARTPOLE_GPC_EPISODE_STEPS:-100}" \
  --spc-samples "${CARTPOLE_GPC_SPC_SAMPLES:-8}" \
  --policy-samples "${CARTPOLE_GPC_POLICY_SAMPLES:-2}" \
  --epochs "${CARTPOLE_GPC_EPOCHS:-100}" \
  --batch-size "${CARTPOLE_GPC_BATCH_SIZE:-128}" \
  --output checkpoints/gpc_cartpole.pt \
  --metrics checkpoints/gpc_cartpole_metrics.json \
  --resume \
  --resume-state checkpoints/gpc_cartpole_resume.pt \
  --skip-internal-eval

python eval/evaluate_cartpole.py \
  --checkpoint checkpoints/gpc_cartpole.pt \
  --output scoring/scores_cartpole.json \
  --episodes "${CARTPOLE_EVAL_EPISODES:-24}" \
  --steps "${CARTPOLE_EVAL_STEPS:-80}"

python - <<'PY'
import json
from pathlib import Path

scores_path = Path("scoring/scores.json")
cartpole_path = Path("scoring/scores_cartpole.json")
scores = json.loads(scores_path.read_text())
cartpole = json.loads(cartpole_path.read_text())
experiments = scores.setdefault("experiments", {})
for name in list(experiments):
    if name.startswith("cartpole_"):
        del experiments[name]
experiments.update(cartpole.get("experiments", {}))
scores_path.write_text(json.dumps(scores, indent=2))
PY

python validate.py --compare
