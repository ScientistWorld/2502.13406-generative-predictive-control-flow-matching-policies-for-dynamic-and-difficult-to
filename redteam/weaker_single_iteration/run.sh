#!/bin/bash
# WEAKER variant: key idea removed. One GPC iteration only, i.e. the flow policy
# is fit once to raw 8-sample SPC data and never bootstraps SPC.  Same seeds.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/weaker_single_iteration
rt_backup
rt_train pendulum "$HERE/ckpt/gpc_pendulum.pt" seed=7 $RT_PEND_REF iterations=1
rt_train cartpole "$HERE/ckpt/gpc_cartpole.pt" seed=11 iterations=1
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
