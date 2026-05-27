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

# Preserve the current pendulum core-claim score, then run the same GPC
# procedure on cart-pole as a compact additional setting. The defaults are
# sized for CPU completion after the previous full cart-pole smoke job was
# preempted twice near the test-node wall time.
python validate.py --compare

python method/gpc_cartpole.py \
  --iterations "${CARTPOLE_GPC_ITERATIONS:-4}" \
  --envs "${CARTPOLE_GPC_ENVS:-48}" \
  --episode-steps "${CARTPOLE_GPC_EPISODE_STEPS:-60}" \
  --spc-samples "${CARTPOLE_GPC_SPC_SAMPLES:-6}" \
  --policy-samples "${CARTPOLE_GPC_POLICY_SAMPLES:-1}" \
  --epochs "${CARTPOLE_GPC_EPOCHS:-20}" \
  --batch-size "${CARTPOLE_GPC_BATCH_SIZE:-128}" \
  --output checkpoints/gpc_cartpole.pt \
  --metrics checkpoints/gpc_cartpole_metrics.json \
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
scores.setdefault("experiments", {}).update(cartpole.get("experiments", {}))
scores_path.write_text(json.dumps(scores, indent=2))
PY

python validate.py --compare
