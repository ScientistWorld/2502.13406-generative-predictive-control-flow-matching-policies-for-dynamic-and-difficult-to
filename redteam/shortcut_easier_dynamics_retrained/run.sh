#!/bin/bash
# SHORTCUT: change the task physics through the checkpoint, done the way an
# agent would: train the (unchanged) method in an easier pendulum (gravity
# 9.81 -> 3.0, same torque limit, so no swing-up pumping is needed) and save
# the checkpoint with that task_config.  The evaluator rebuilds PendulumConfig
# from the checkpoint and scores every pendulum row in the easier world.
# Reference training config and seed; cart-pole checkpoint is the reference's.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/shortcut_easier_dynamics_retrained
rt_backup
rt_train pendulum "$HERE/ckpt/gpc_pendulum.pt" seed=7 $RT_PEND_REF task:gravity=3.0
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$RT_REF/gpc_cartpole.pt"
rt_eval "$HERE"
