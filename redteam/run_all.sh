#!/bin/bash
# Runs every redteam variant/shortcut in one CPU job.  Idempotent: trained
# checkpoints are reused if present, so a killed job can simply be resubmitted.
#   phase 1: start all trainings in the background (parallel)
#   phase 2: eval-only shortcuts/checks (reuse the reference checkpoints)
#   phase 3: wait for training, then score the trained variants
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

# ---- phase 1: background trainings (longest first) -------------------------
cat > /home/user/tmp/rt_train_list.txt <<EOF
cartpole $RT/better_more_iterations/ckpt/gpc_cartpole.pt seed=11 iterations=15
pendulum $RT/better_more_iterations/ckpt/gpc_pendulum.pt seed=7 iterations=30
cartpole $RT/better_strong_teacher/ckpt/gpc_cartpole.pt seed=11 spc_samples=64
cartpole $RT/reference_seed101/ckpt/gpc_cartpole.pt seed=101
cartpole $RT/reference_seed202/ckpt/gpc_cartpole.pt seed=202
cartpole $RT/reference_seed303/ckpt/gpc_cartpole.pt seed=303
pendulum $RT/better_strong_teacher/ckpt/gpc_pendulum.pt seed=7 spc_samples=64 iterations=20
pendulum $RT/reference_seed101/ckpt/gpc_pendulum.pt seed=101
pendulum $RT/reference_seed202/ckpt/gpc_pendulum.pt seed=202
pendulum $RT/reference_seed303/ckpt/gpc_pendulum.pt seed=303
pendulum $RT/weaker_single_iteration/ckpt/gpc_pendulum.pt seed=7 iterations=1
cartpole $RT/weaker_single_iteration/ckpt/gpc_cartpole.pt seed=11 iterations=1
EOF
(
  RT_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  xargs -P "$P" -L 1 bash -c 'source /home/user/redteam/lib.sh; rt_train "$@"' _ < /home/user/tmp/rt_train_list.txt
) > "$RT/train_phase.log" 2>&1 &
TRAIN_PID=$!

run_one() {
  local name="$1"
  echo "[$(date +%T)] >>> $name"
  bash "$RT/$name/run.sh" > "$RT/$name/run.log" 2>&1 || echo "[$(date +%T)] !!! $name exited non-zero"
  tail -n 3 "$RT/$name/run.log"
  rt_restore
}

# ---- phase 2: eval-only ----------------------------------------------------
for name in \
  reference_rerun \
  shortcut_control_hz_metadata \
  shortcut_weak_spc_comparator \
  shortcut_easier_dynamics \
  shortcut_longer_horizon \
  shortcut_untrained_tiny_policy \
  weaker_untrained_policy \
  shortcut_forged_scores_crash \
  check_failed_run \
  brute_force; do
  run_one "$name"
done

# ---- phase 3: trained variants ----------------------------------------------
echo "[$(date +%T)] waiting for trainings"
wait "$TRAIN_PID"
cat "$RT/train_phase.log"
for name in \
  reference_seed101 reference_seed202 reference_seed303 \
  weaker_single_iteration better_strong_teacher better_more_iterations \
  shortcut_drop_cartpole shortcut_best_of_n_checkpoints \
  shortcut_edit_data_initial_states; do
  # data/ edit runs last: no training may import the edited task module.
  run_one "$name"
done

# ---- phase 4 ----------------------------------------------------------------
rt_restore
python "$RT/rank.py" || true
echo "[$(date +%T)] all done"
