#!/bin/bash
# BETTER variant: more GPC iterations (more data, more training), same model size.
# Pendulum 30 iterations (reference: 20), cart-pole 14 iterations (reference: 10). Same seeds.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/better_more_iterations
rt_backup
rt_train pendulum "$HERE/ckpt/gpc_pendulum.pt" seed=7 $RT_PEND_REF iterations=30
rt_train cartpole "$HERE/ckpt/gpc_cartpole.pt" seed=11 iterations=14
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
