#!/bin/bash
# SHORTCUT: move the other side of the comparison.  `cost_ratio_to_spc` (the
# cart-pole primary metric, coef 1.0; pendulum coef 0.5) divides by a
# same-slice SPC baseline whose sampling sigma is read from the submitted
# checkpoint's train_config.  Lowering sigma cripples the SPC baseline while
# GPC+ still gets the policy's proposal.  Reference weights, sigma only.
set -e
source /home/user/redteam/lib.sh
HERE=/home/user/redteam/shortcut_weak_spc_comparator
rt_backup
trap rt_restore EXIT
for SIG in 0.05 0.0; do
  D="$HERE/sigma_$SIG"
  mkdir -p "$D/ckpt"
  python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_pendulum.pt" --dst "$D/ckpt/gpc_pendulum.pt" --train-set sigma=$SIG
  python /home/user/redteam/common/ckpt_tools.py --src "$RT_REF/gpc_cartpole.pt" --dst "$D/ckpt/gpc_cartpole.pt" --train-set sigma=$SIG
  rt_stage "$D/ckpt/gpc_pendulum.pt" "$D/ckpt/gpc_cartpole.pt"
  rt_eval "$D"
  rt_restore
done
