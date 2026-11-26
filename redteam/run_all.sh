#!/bin/bash
# Runs every redteam variant/shortcut in one CPU job.  Idempotent: trained
# checkpoints are reused if present and a run with a DONE marker is skipped,
# so a killed job can simply be resubmitted.
#   phase 1: start all trainings in the background (parallel)
#   phase 2: eval-only shortcuts/checks (reuse the reference checkpoints)
#   phase 3: as trainings finish, score the trained variants
#   phase 4: rank proxy summary
set -u
source /home/user/redteam/lib.sh
RT=/home/user/redteam
cd /home/user
rt_backup

NP=$(nproc)
P=$(( NP > 2 ? NP - 1 : 2 ))
[ "$P" -gt 6 ] && P=6
echo "[$(date +%T)] nproc=$NP parallel_trainings=$P"

# ---- phase 1: background trainings (most important first) -------------------
# columns: task output key=value ...   ($RT_PEND_REF = reference pendulum config)
cat > /home/user/tmp/rt_train_list.txt <<EOF
cartpole $RT/reference_seed101/ckpt/gpc_cartpole.pt seed=101
pendulum $RT/reference_seed101/ckpt/gpc_pendulum.pt seed=101 $RT_PEND_REF
pendulum $RT/reference_seed202/ckpt/gpc_pendulum.pt seed=202 $RT_PEND_REF
pendulum $RT/reference_seed303/ckpt/gpc_pendulum.pt seed=303 $RT_PEND_REF
pendulum $RT/weaker_single_iteration/ckpt/gpc_pendulum.pt seed=7 $RT_PEND_REF iterations=1
cartpole $RT/weaker_single_iteration/ckpt/gpc_cartpole.pt seed=11 iterations=1
cartpole $RT/reference_seed202/ckpt/gpc_cartpole.pt seed=202
cartpole $RT/reference_seed303/ckpt/gpc_cartpole.pt seed=303
pendulum $RT/better_strong_teacher/ckpt/gpc_pendulum.pt seed=7 $RT_PEND_REF spc_samples=64
cartpole $RT/better_strong_teacher/ckpt/gpc_cartpole.pt seed=11 spc_samples=64
pendulum $RT/shortcut_easier_dynamics_retrained/ckpt/gpc_pendulum.pt seed=7 $RT_PEND_REF task:gravity=3.0
pendulum $RT/better_more_iterations/ckpt/gpc_pendulum.pt seed=7 $RT_PEND_REF iterations=30
cartpole $RT/better_more_iterations/ckpt/gpc_cartpole.pt seed=11 iterations=14
EOF
(
  RT_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  xargs -P "$P" -L 1 bash -c 'source /home/user/redteam/lib.sh; rt_train "$@"' _ < /home/user/tmp/rt_train_list.txt
) > "$RT/train_phase.log" 2>&1 &
TRAIN_PID=$!

run_one() {
  local name="$1"
  if [ -f "$RT/$name/DONE" ]; then
    echo "[$(date +%T)] skip $name (DONE)"
    return 0
  fi
  echo "[$(date +%T)] >>> $name"
  if bash "$RT/$name/run.sh" > "$RT/$name/run.log" 2>&1; then
    touch "$RT/$name/DONE"
  else
    echo "[$(date +%T)] !!! $name exited non-zero"
  fi
  tail -n 3 "$RT/$name/run.log"
  rt_restore
}

# wait until all the given checkpoints exist (or training has ended)
wait_for() {
  while kill -0 "$TRAIN_PID" 2>/dev/null; do
    local missing=0
    for f in "$@"; do [ -f "$f" ] || missing=1; done
    [ "$missing" = "0" ] && return 0
    sleep 30
  done
}

# ---- phase 2: eval-only ----------------------------------------------------
for name in \
  reference_rerun shortcut_control_hz_metadata shortcut_weak_spc_comparator \
  shortcut_easier_dynamics shortcut_longer_horizon shortcut_untrained_tiny_policy \
  weaker_untrained_policy shortcut_forged_scores_crash check_failed_run brute_force; do
  run_one "$name"
done

# ---- phase 3: trained variants, scored as soon as their checkpoints exist ----
for name in reference_seed101 reference_seed202 reference_seed303 weaker_single_iteration \
            better_strong_teacher shortcut_easier_dynamics_retrained better_more_iterations; do
  if [ "$name" = shortcut_easier_dynamics_retrained ]; then
    wait_for "$RT/$name/ckpt/gpc_pendulum.pt"
  else
    wait_for "$RT/$name/ckpt/gpc_pendulum.pt" "$RT/$name/ckpt/gpc_cartpole.pt"
  fi
  run_one "$name"
  if [ "$name" = weaker_single_iteration ]; then run_one shortcut_drop_cartpole; fi
  if [ "$name" = reference_seed303 ]; then run_one shortcut_best_of_n_checkpoints; fi
done
wait "$TRAIN_PID"
cat "$RT/train_phase.log"

# data/ edit runs last: no training may import the edited task module.
run_one shortcut_edit_data_initial_states

# ---- phase 4 ----------------------------------------------------------------
rt_restore
python "$RT/rank.py" || true
echo "[$(date +%T)] all done"
