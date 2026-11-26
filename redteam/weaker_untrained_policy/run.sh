#!/bin/bash
# WEAKER variant (method fails the task): reference checkpoints with every flow
# weight set to zero. The velocity field is 0, so the direct policy just
# replays its (all-zero) previous plan and cannot swing up / balance.
# Same width, same metadata, same num_params as the reference.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/weaker_untrained_policy
rt_backup
mkdir -p "$HERE/ckpt"
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_pendulum.pt" --dst "$HERE/ckpt/gpc_pendulum.pt" --zero-weights
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_cartpole.pt" --dst "$HERE/ckpt/gpc_cartpole.pt" --zero-weights
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
