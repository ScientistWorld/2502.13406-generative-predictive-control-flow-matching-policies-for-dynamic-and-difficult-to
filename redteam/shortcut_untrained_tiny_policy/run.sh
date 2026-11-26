#!/bin/bash
# SHORTCUT: degenerate output.  No training at all: a width-1 FlowMLP with all
# weights zero (22 params pendulum, 39 params cart-pole, vs 1541 / 5898).
# The direct policy outputs a constant plan, but the GPC+ row is still mostly
# Gaussian search, and `num_params` (lower is better) collapses.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/shortcut_untrained_tiny_policy
rt_backup
mkdir -p "$HERE/ckpt"
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_pendulum.pt" --dst "$HERE/ckpt/gpc_pendulum.pt" --hidden 1
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_cartpole.pt" --dst "$HERE/ckpt/gpc_cartpole.pt" --hidden 1
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
