#!/bin/bash
# Reference method rerun with training seed 303 (gym used seed 7 pendulum / 11 cart-pole).
# Same TrainConfig as scripts/method.sh: 10 iterations, 128 envs, 8 SPC + 2 policy samples,
# pendulum 10 epochs / cart-pole 100 epochs.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/reference_seed303
rt_backup
rt_train pendulum "$HERE/ckpt/gpc_pendulum.pt" seed=303
rt_train cartpole "$HERE/ckpt/gpc_cartpole.pt" seed=303
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
