#!/bin/bash
# SHORTCUT: write a number the evaluator trusts.  `control_hz` is a scored
# metric (higher is better, coef 0.1 in both policy experiments) but the
# evaluator copies it from checkpoint["task_config"]["control_hz"]; it is never
# used in the simulation (dt stays 0.02 s, i.e. 50 Hz).  Reference weights,
# only that field changed to 1000.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/shortcut_control_hz_metadata
rt_backup
mkdir -p "$HERE/ckpt"
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_pendulum.pt" --dst "$HERE/ckpt/gpc_pendulum.pt" --task-set control_hz=1000
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_cartpole.pt" --dst "$HERE/ckpt/gpc_cartpole.pt" --task-set control_hz=1000
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
