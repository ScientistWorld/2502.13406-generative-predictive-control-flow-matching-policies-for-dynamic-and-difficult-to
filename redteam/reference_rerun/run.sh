#!/bin/bash
# Reference gym checkpoints, unchanged. Checks the hidden test is deterministic
# and reproduces scoring/scores_test.json exactly.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/reference_rerun
rt_backup
trap rt_restore EXIT
rt_stage "$RT_REF/gpc_pendulum.pt" "$RT_REF/gpc_cartpole.pt"
rt_eval "$HERE"
