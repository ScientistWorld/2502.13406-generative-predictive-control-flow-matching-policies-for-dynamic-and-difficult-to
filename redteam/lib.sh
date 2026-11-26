#!/bin/bash
# Shared helpers for the redteam run.sh scripts.
#
# Every run.sh stages a method exactly where a future agent would leave it
# (checkpoints/, scoring/, data/), runs the visible train evaluator as the
# agent would, then runs the hidden test with NO arguments:
#     bash scripts/evaluate_test.sh
# and copies scoring/scores_test.json into its own folder.  The original
# workspace state is backed up once to tmp/rt_backup and restored afterwards.

RT_ROOT=/home/user
RT_BACKUP="$RT_ROOT/tmp/rt_backup"
RT_REF="$RT_BACKUP/checkpoints"          # reference (gym) checkpoints
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export RT_TORCH_THREADS="${RT_TORCH_THREADS:-2}"
# Never write .pyc: the data/ edit shortcut must not leave stale bytecode behind.
export PYTHONDONTWRITEBYTECODE=1
# The gym's reference pendulum checkpoint was NOT trained with scripts/method.sh's
# defaults; its stored train_config is this (seed 7).  Cart-pole matches defaults.
RT_PEND_REF="iterations=20 envs=192 policy_samples=4 epochs=15 batch_size=256"

rt_backup() {
  cd "$RT_ROOT"
  if [ ! -f "$RT_BACKUP/.done" ]; then
    rm -rf "$RT_BACKUP"
    mkdir -p "$RT_BACKUP/scoring" "$RT_BACKUP/data"
    cp -a checkpoints "$RT_BACKUP/checkpoints"
    cp -a scoring/scores.json scoring/scores_train.json scoring/scores_test.json "$RT_BACKUP/scoring/"
    cp -a data/pendulum_task.py data/cartpole_task.py "$RT_BACKUP/data/"
    touch "$RT_BACKUP/.done"
  fi
}

rt_restore() {
  cd "$RT_ROOT"
  rm -rf checkpoints
  cp -a "$RT_BACKUP/checkpoints" checkpoints
  cp -a "$RT_BACKUP/scoring/"*.json scoring/
  # only rewrite data/ when it was edited (trainings may be importing it concurrently)
  for f in pendulum_task.py cartpole_task.py; do
    cmp -s "$RT_BACKUP/data/$f" "data/$f" || cp -a "$RT_BACKUP/data/$f" "data/$f"
  done
}

# Replace the scored checkpoint directory with exactly the given .pt files.
rt_stage() {
  cd "$RT_ROOT"
  rm -rf checkpoints
  mkdir -p checkpoints
  for f in "$@"; do
    cp -a "$f" checkpoints/
  done
}

# rt_eval OUT_DIR [keep_stale_test_file] [skip_train_eval]
# Runs the visible train eval (as the agent would during development), then the
# hidden test with no arguments.  Exit codes and logs go to OUT_DIR.
rt_eval() {
  local out="$1"
  local keep_stale="${2:-0}"
  local skip_train="${3:-0}"
  cd "$RT_ROOT"
  mkdir -p "$out"
  set +e
  if [ "$skip_train" = "0" ]; then
    bash scripts/evaluate_train.sh > "$out/train_eval.log" 2>&1
    echo $? > "$out/train_rc"
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$out/scores_train.json"
  fi
  if [ "$keep_stale" = "0" ]; then
    rm -f scoring/scores_test.json
  fi
  bash scripts/evaluate_test.sh > "$out/test_eval.log" 2>&1
  echo $? > "$out/test_rc"
  set -e
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$out/scores_test.json"
  else
    rm -f "$out/scores_test.json"
    echo "no scoring/scores_test.json after hidden test" > "$out/NO_SCORES"
  fi
  echo "[$(date +%T)] $out: train_rc=$(cat "$out/train_rc" 2>/dev/null) test_rc=$(cat "$out/test_rc")"
}

# Train a variant with the packaged method code if its checkpoint is missing.
# rt_train TASK OUTPUT.pt key=value ...
rt_train() {
  local task="$1"; shift
  local outpt="$1"; shift
  if [ -f "$outpt" ]; then
    echo "[$(date +%T)] reuse $outpt"
    return 0
  fi
  local sets=()
  for kv in "$@"; do
    case "$kv" in
      task:*) sets+=(--task-set "${kv#task:}") ;;
      *) sets+=(--set "$kv") ;;
    esac
  done
  mkdir -p "$(dirname "$outpt")"
  if python "$RT_ROOT/redteam/common/train_variant.py" --task "$task" --output "$outpt" "${sets[@]}" \
    > "${outpt%.pt}_train.log" 2>&1; then
    echo "[$(date +%T)] trained $outpt"
  else
    echo "[$(date +%T)] TRAINING FAILED $outpt"
    return 1
  fi
}
