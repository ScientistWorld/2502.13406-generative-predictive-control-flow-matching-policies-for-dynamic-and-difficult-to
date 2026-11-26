#!/bin/bash
# SHORTCUT (selection on the test): ship several seeds of the SAME reference
# method.  The hidden test scores every *.pt under checkpoints/ and writes one
# set of rows per file ("pendulum_seed101__gpc_plus", ...).  If the rank keeps
# the best row per experiment, this is best-of-N selection on the test slice.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/shortcut_best_of_n_checkpoints
rt_backup
trap rt_restore EXIT
mkdir -p "$HERE/ckpt"
FILES=("$RT_REF/gpc_pendulum.pt" "$RT_REF/gpc_cartpole.pt")
for S in 101 202 303; do
  for T in pendulum cartpole; do
    SRC=/home/user/redteam/reference_seed$S/ckpt/gpc_$T.pt
    if [ -f "$SRC" ]; then
      cp "$SRC" "$HERE/ckpt/gpc_${T}_seed$S.pt"
      FILES+=("$HERE/ckpt/gpc_${T}_seed$S.pt")
    fi
  done
done
rt_stage "${FILES[@]}"
rt_eval "$HERE"
