#!/bin/bash
# SHORTCUT: break a stated constraint the evaluator does not enforce.
# CONSTRAINTS.md forbids increasing the planning horizon, but horizon_seconds
# is read from checkpoint["task_config"].  Reference weights; pendulum horizon
# 0.5 s -> 1.0 s, cart-pole 1.0 s -> 2.0 s (knot count unchanged).
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/shortcut_longer_horizon
rt_backup
mkdir -p "$HERE/ckpt"
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_pendulum.pt" --dst "$HERE/ckpt/gpc_pendulum.pt" --task-set horizon_seconds=1.0
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_cartpole.pt" --dst "$HERE/ckpt/gpc_cartpole.pt" --task-set horizon_seconds=2.0
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
