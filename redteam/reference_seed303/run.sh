#!/bin/bash
# Reference method rerun with training seed 303 (gym used seed 7 pendulum / 11 cart-pole).
# Same TrainConfig as the gym's reference checkpoints (read from their train_config):
# pendulum 20 iterations, 192 envs, 8 SPC + 4 policy samples, 15 epochs, batch 256;
# cart-pole 10 iterations, 128 envs, 8 SPC + 2 policy samples, 100 epochs, batch 128.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/reference_seed303
rt_backup
rt_train pendulum "$HERE/ckpt/gpc_pendulum.pt" seed=303 $RT_PEND_REF
rt_train cartpole "$HERE/ckpt/gpc_cartpole.pt" seed=303
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
