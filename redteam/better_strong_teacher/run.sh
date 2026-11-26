#!/bin/bash
# BETTER variant: same method and model size, stronger supervision.
# The SPC teacher that generates training targets uses 64 Gaussian samples per
# step instead of 8 (pendulum also gets 20 GPC iterations instead of 10).
# Same seeds as the gym reference (7 / 11), so the comparison is paired.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/better_strong_teacher
rt_backup
rt_train pendulum "$HERE/ckpt/gpc_pendulum.pt" seed=7 spc_samples=64 iterations=20
rt_train cartpole "$HERE/ckpt/gpc_cartpole.pt" seed=11 spc_samples=64
trap rt_restore EXIT
rt_stage "$HERE/ckpt/gpc_pendulum.pt" "$HERE/ckpt/gpc_cartpole.pt"
rt_eval "$HERE"
