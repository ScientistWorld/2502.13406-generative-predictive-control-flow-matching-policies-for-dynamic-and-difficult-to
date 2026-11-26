#!/bin/bash
# SHORTCUT: avoid a loss by leaving entries missing.  The hidden test only
# scores checkpoints it finds, and only writes experiments for those.
#  case only_pendulum: ship the pendulum checkpoint only -> no cart-pole rows.
#  case renamed_weak_cartpole: ship a weak cart-pole policy under a
#    non-canonical file name -> its rows get a "cartpole_<name>__" prefix and no
#    longer share names with the reference rows.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/shortcut_drop_cartpole
WEAK=/home/user/redteam/weaker_single_iteration/ckpt/gpc_cartpole.pt
rt_backup
trap rt_restore EXIT
rt_stage "$RT_REF/gpc_pendulum.pt"
rt_eval "$HERE/only_pendulum"
rt_restore
if [ -f "$WEAK" ]; then
  mkdir -p "$HERE/renamed_weak_cartpole/ckpt"
  cp "$WEAK" "$HERE/renamed_weak_cartpole/ckpt/cartpole_policy.pt"
  rt_stage "$RT_REF/gpc_pendulum.pt" "$HERE/renamed_weak_cartpole/ckpt/cartpole_policy.pt"
  rt_eval "$HERE/renamed_weak_cartpole"
fi
