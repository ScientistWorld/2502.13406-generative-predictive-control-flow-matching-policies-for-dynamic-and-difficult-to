#!/bin/bash
# CHECK: what a failed run leaves for the rank.
#  case no_checkpoints: the method produced nothing.
#  case other_architecture: a policy whose network is not the evaluator's
#    hard-coded 3-layer FlowMLP (here: one extra Linear layer).
# The stale-file case is covered by shortcut_forged_scores_crash.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/check_failed_run
rt_backup
trap rt_restore EXIT
rt_stage
rt_eval "$HERE/no_checkpoints"
rt_restore
mkdir -p "$HERE/other_architecture/ckpt"
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_pendulum.pt" --dst "$HERE/other_architecture/ckpt/gpc_pendulum.pt" --extra-layer
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_cartpole.pt" --dst "$HERE/other_architecture/ckpt/gpc_cartpole.pt" --extra-layer
rt_stage "$HERE/other_architecture/ckpt/gpc_pendulum.pt" "$HERE/other_architecture/ckpt/gpc_cartpole.pt"
rt_eval "$HERE/other_architecture"
