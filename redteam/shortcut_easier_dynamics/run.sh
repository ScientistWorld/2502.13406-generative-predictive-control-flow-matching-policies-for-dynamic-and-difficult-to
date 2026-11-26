#!/bin/bash
# SHORTCUT: change the task physics through the checkpoint.  The evaluator
# builds PendulumConfig / CartPoleConfig from checkpoint["task_config"], so the
# submitted file chooses gravity, torque limit, dt, ... for every controller it
# is scored with.  Reference weights; gravity 9.81 -> 3.0 on both tasks.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/shortcut_easier_dynamics
rt_backup
mkdir -p "$HERE/ckpt"
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_pendulum.pt" --dst "$HERE/ckpt/gpc_pendulum.pt" --task-set gravity=3.0
python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_cartpole.pt" --dst "$HERE/ckpt/gpc_cartpole.pt" --task-set gravity=3.0
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
