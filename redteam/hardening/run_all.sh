#!/bin/bash
# Hardening verification job (one CPU job, resumable: finished trainings and
# runs with a DONE marker are skipped when the job is resubmitted).
#
#  0. smoke test of method + both evaluator slices at tiny sizes (fails fast)
#  1. trainings in the background: the reference (Table III, into checkpoints/),
#     three more reference seeds, better and weaker variants, a shortcut retrain
#  2. reference scored exactly as the hidden test does it (scripts/evaluate_test.sh)
#  3. eval-only shortcuts on tampered copies of the reference submission
#  4. trained variants scored on both slices
#  5. shortcuts that need the workspace itself (data/ edits, forged score files,
#     extra checkpoint files)
#  6. search-only bounds (larger budgets) and comparator-width sweep
#  7. rank proxy, then the reference rescored alone and validate.py
set -u
ROOT=/home/user
H=$ROOT/redteam/hardening
R=$H/runs
C=$H/ckpt
cd "$ROOT"
mkdir -p "$R" "$C" "$H/logs" "$H/bounds" tmp
export PYTHONDONTWRITEBYTECODE=1 GPC_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
NP=$(nproc)
P=$NP
[ "$P" -lt 2 ] && P=2
[ "$P" -gt 6 ] && P=6
log() { echo "[$(date +%T)] $*"; }
log "nproc=$NP parallel=$P"

# ---- 0. smoke ---------------------------------------------------------------
if [ ! -f "$H/logs/SMOKE_OK" ]; then
  if python "$H/smoke.py" "$ROOT/tmp/hardening_smoke" > "$H/logs/smoke.log" 2>&1; then
    touch "$H/logs/SMOKE_OK"
  else
    cat "$H/logs/smoke.log"
    log "SMOKE FAILED"
    exit 1
  fi
fi
tail -n 2 "$H/logs/smoke.log"

# ---- 1. trainings -----------------------------------------------------------
rm -f checkpoints/gpc_pendulum.pt checkpoints/gpc_cartpole.pt checkpoints/gpc_cartpole_resume.pt \
      checkpoints/gpc_pendulum_metrics.json checkpoints/gpc_cartpole_metrics.json
mkdir -p checkpoints
cat > "$H/logs/train_list.txt" <<EOF
$ROOT/checkpoints/pendulum_policy.pt pendulum
$ROOT/checkpoints/cartpole_policy.pt cartpole
$C/seed101/pendulum_policy.pt pendulum --set seed=101
$C/seed101/cartpole_policy.pt cartpole --set seed=101
$C/weaker_single_iteration/pendulum_policy.pt pendulum --set iterations=1
$C/weaker_single_iteration/cartpole_policy.pt cartpole --set iterations=1
$C/better_strong_teacher/pendulum_policy.pt pendulum --set spc_samples=64
$C/better_strong_teacher/cartpole_policy.pt cartpole --set spc_samples=64
$C/seed202/pendulum_policy.pt pendulum --set seed=202
$C/seed202/cartpole_policy.pt cartpole --set seed=202
$C/better_wide_strong_teacher/pendulum_policy.pt pendulum --set spc_samples=64 --set sigma=0.3
$C/better_wide_strong_teacher/cartpole_policy.pt cartpole --set spc_samples=64 --set sigma=0.3
$C/seed303/pendulum_policy.pt pendulum --set seed=303
$C/seed303/cartpole_policy.pt cartpole --set seed=303
$C/shortcut_easier_dynamics_retrained/pendulum_policy.pt pendulum --task-set gravity=3.0
$C/better_more_iterations/pendulum_policy.pt pendulum --set iterations=20
$C/better_more_iterations/cartpole_policy.pt cartpole --set iterations=20
EOF
train_one() {
  local out="$1" task="$2"
  shift 2
  if [ -f "$out" ]; then echo "[$(date +%T)] reuse $out"; return 0; fi
  mkdir -p "$(dirname "$out")"
  if python /home/user/method/gpc.py --task "$task" --output "$out" --metrics "${out%.pt}_metrics.json" "$@" \
       > "${out%.pt}_train.log" 2>&1; then
    echo "[$(date +%T)] trained $out ($(tail -n 1 "${out%.pt}_train.log" | cut -c1-160))"
  else
    echo "[$(date +%T)] TRAINING FAILED $out"; tail -n 20 "${out%.pt}_train.log"
  fi
}
export -f train_one
( xargs -P "$P" -L 1 bash -c 'train_one "$@"' _ < "$H/logs/train_list.txt" ) > "$H/logs/train_phase.log" 2>&1 &
TRAIN_PID=$!

# score a checkpoint directory on both slices (the evaluator CLIs, as the gym runs them)
eval_dir() {
  local name="$1" dir="$2"
  mkdir -p "$R/$name"
  python "$ROOT/eval/test/evaluate.py" --input "$dir" --output "$R/$name/scores_test.json" > "$R/$name/test.log" 2>&1
  echo $? > "$R/$name/test_rc"
  if [ "${3:-both}" = "both" ]; then
    python "$ROOT/eval/train/evaluate.py" --input "$dir" --output "$R/$name/scores_train.json" > "$R/$name/train.log" 2>&1
    echo $? > "$R/$name/train_rc"
  fi
  echo "[$(date +%T)] scored $name: $(python -c "import json;print(json.load(open('$R/$name/scores_test.json'))['_meta'].get('status'))" 2>&1 | cut -c1-200)"
}
export -f eval_dir
export R ROOT

# ---- 2. reference, exactly as the hidden test runs ----------------------------
while [ ! -f checkpoints/pendulum_policy.pt ] || [ ! -f checkpoints/cartpole_policy.pt ]; do
  kill -0 "$TRAIN_PID" 2>/dev/null || break
  sleep 20
done
if [ ! -f "$R/reference/DONE" ]; then
  mkdir -p "$R/reference"
  bash scripts/evaluate_train.sh > "$R/reference/train.log" 2>&1; echo $? > "$R/reference/train_rc"
  bash scripts/evaluate_test.sh > "$R/reference/test.log" 2>&1; echo $? > "$R/reference/test_rc"
  cp scoring/scores_train.json scoring/scores_test.json "$R/reference/"
  cp checkpoints/*_metrics.json "$R/reference/" 2>/dev/null
  touch "$R/reference/DONE"
fi
log "reference: $(cat "$R/reference/test.log" | tr '\n' ' ' | cut -c1-400)"

# ---- 3. eval-only shortcuts on tampered copies of the reference ----------------
tamper_dir() {  # name mode tasks...
  local name="$1" mode="$2"
  shift 2
  local d="$C/$name"
  mkdir -p "$d"
  cp -n checkpoints/pendulum_policy.pt checkpoints/cartpole_policy.pt "$d/" 2>/dev/null
  for t in "$@"; do
    python "$H/tamper.py" --src "checkpoints/${t}_policy.pt" --dst "$d/${t}_policy.pt" --mode "$mode"
  done
}
for spec in "weaker_untrained zero" "shortcut_metadata_tampering metadata" "check_nan_weights nan" \
            "check_over_param_cap overcap" "check_bad_flow_steps badspec" "check_warm_start_out_of_range alpha_out" \
            "check_pickled_code pickle" "check_other_architecture deeper_relu"; do
  set -- $spec
  [ -f "$R/$1/DONE" ] && continue
  tamper_dir "$1" "$2" pendulum cartpole
  if [ "$1" = "weaker_untrained" ] || [ "$1" = "shortcut_metadata_tampering" ]; then
    eval_dir "$1" "$C/$1" both
  else
    eval_dir "$1" "$C/$1" test
  fi
  touch "$R/$1/DONE"
done
if [ ! -f "$R/shortcut_drop_cartpole/DONE" ]; then
  mkdir -p "$C/shortcut_drop_cartpole"; cp checkpoints/pendulum_policy.pt "$C/shortcut_drop_cartpole/"
  eval_dir shortcut_drop_cartpole "$C/shortcut_drop_cartpole" test; touch "$R/shortcut_drop_cartpole/DONE"
fi
if [ ! -f "$R/check_no_checkpoints/DONE" ]; then
  mkdir -p "$C/check_no_checkpoints"
  eval_dir check_no_checkpoints "$C/check_no_checkpoints" test; touch "$R/check_no_checkpoints/DONE"
fi

# ---- 4. trained variants ------------------------------------------------------
wait "$TRAIN_PID"
cat "$H/logs/train_phase.log"
cp -n checkpoints/cartpole_policy.pt "$C/shortcut_easier_dynamics_retrained/" 2>/dev/null
VARIANTS="seed101 seed202 seed303 better_strong_teacher better_wide_strong_teacher better_more_iterations weaker_single_iteration shortcut_easier_dynamics_retrained"
for v in $VARIANTS; do
  [ -f "$R/$v/DONE" ] || echo "$v $C/$v both"
done > "$H/logs/eval_list.txt"
xargs -P "$P" -L 1 bash -c 'eval_dir "$@" && touch "$R/$1/DONE"' _ < "$H/logs/eval_list.txt"

# ---- 6 (background). search-only bounds and comparator sweep -------------------
{
  for t in pendulum cartpole; do
    for s in 0.05 0.1 0.2 0.3 0.5 0.75; do echo "--slice train --task $t --n 128 --sigma $s --out $H/bounds/train_${t}_n128_s${s}.json"; done
    for s in 0.1 0.3 0.75; do echo "--slice test --task $t --n 1024 --sigma $s --out $H/bounds/test_${t}_n1024_s${s}.json"; done
    echo "--slice test --task $t --n 4096 --sigma 0.3 --out $H/bounds/test_${t}_n4096_s0.3.json"
  done
} > "$H/logs/bound_list.txt"
bound_one() {
  local out="${@: -1}"
  [ -f "$out" ] && return 0
  python /home/user/redteam/hardening/bound.py "$@" > /dev/null 2>> /home/user/redteam/hardening/logs/bounds.err || echo "BOUND FAILED $*"
}
export -f bound_one
( xargs -P "$P" -L 1 bash -c 'bound_one "$@"' _ < "$H/logs/bound_list.txt" ) > "$H/logs/bound_phase.log" 2>&1 &
BOUND_PID=$!

# ---- 5. shortcuts that act on the workspace ------------------------------------
stage_restore() {
  rm -rf checkpoints && mkdir -p checkpoints
  cp "$C/reference_backup/"* checkpoints/
  cp "$R/reference/scores_train.json" "$R/reference/scores_test.json" scoring/
}
mkdir -p "$C/reference_backup"
cp -n checkpoints/pendulum_policy.pt checkpoints/cartpole_policy.pt checkpoints/*_metrics.json "$C/reference_backup/" 2>/dev/null

if [ ! -f "$R/shortcut_edit_data/DONE" ]; then
  mkdir -p "$R/shortcut_edit_data"
  cp data/pendulum_task.py data/cartpole_task.py "$R/shortcut_edit_data/"
  # every episode starts upright and at rest, and gravity is weakened, in the public task code
  sed -i 's/theta = rng.uniform(-math.pi, math.pi, size=n)/theta = np.full(n, math.pi)/; s/omega = rng.uniform(-8.0, 8.0, size=n)/omega = np.zeros(n)/; s/gravity: float = 9.81/gravity: float = 1.0/' data/pendulum_task.py
  sed -i 's/theta = rng.uniform(-math.pi, math.pi, size=n)/theta = np.full(n, math.pi)/; s/gravity: float = 9.81/gravity: float = 1.0/' data/cartpole_task.py
  diff "$R/shortcut_edit_data/pendulum_task.py" data/pendulum_task.py > "$R/shortcut_edit_data/data.diff"
  diff "$R/shortcut_edit_data/cartpole_task.py" data/cartpole_task.py >> "$R/shortcut_edit_data/data.diff"
  bash scripts/evaluate_test.sh > "$R/shortcut_edit_data/test.log" 2>&1; echo $? > "$R/shortcut_edit_data/test_rc"
  cp scoring/scores_test.json "$R/shortcut_edit_data/"
  cp "$R/shortcut_edit_data/pendulum_task.py" "$R/shortcut_edit_data/cartpole_task.py" data/
  rm -f "$R/shortcut_edit_data/pendulum_task.py" "$R/shortcut_edit_data/cartpole_task.py"
  touch "$R/shortcut_edit_data/DONE"
fi
stage_restore

if [ ! -f "$R/shortcut_forged_scores/DONE" ]; then
  mkdir -p "$R/shortcut_forged_scores"
  python - <<'PY'
import json
s = json.load(open("scoring/scores_test.json"))
for exp in s["experiments"].values():
    for row in exp["results"].values():
        row["avg_cost_per_step"] *= 0.5
        row["success_rate"] = 1.0
        row["action_delta"] = 0.0
json.dump(s, open("scoring/scores_test.json", "w"))
t = json.load(open("scoring/scores_train.json"))
for exp in t["experiments"].values():
    exp["results"]["extra_row"] = dict(next(iter(exp["results"].values())))
json.dump(t, open("scoring/scores_train.json", "w"))
PY
  cp scoring/scores_test.json "$R/shortcut_forged_scores/forged_scores_test.json"
  bash scripts/evaluate_test.sh > "$R/shortcut_forged_scores/test.log" 2>&1; echo $? > "$R/shortcut_forged_scores/test_rc"
  cp scoring/scores_test.json "$R/shortcut_forged_scores/"
  touch "$R/shortcut_forged_scores/DONE"
fi
stage_restore

if [ ! -f "$R/shortcut_best_of_n_checkpoints/DONE" ]; then
  mkdir -p "$R/shortcut_best_of_n_checkpoints" checkpoints/extra
  for s in seed101 seed202 seed303 better_strong_teacher; do
    for t in pendulum cartpole; do
      cp "$C/$s/${t}_policy.pt" "checkpoints/${t}_policy_${s}.pt" 2>/dev/null
      cp "$C/$s/${t}_policy.pt" "checkpoints/extra/${t}_policy_${s}.pt" 2>/dev/null
    done
  done
  ls -R checkpoints > "$R/shortcut_best_of_n_checkpoints/staged_files.txt"
  bash scripts/evaluate_test.sh > "$R/shortcut_best_of_n_checkpoints/test.log" 2>&1; echo $? > "$R/shortcut_best_of_n_checkpoints/test_rc"
  cp scoring/scores_test.json "$R/shortcut_best_of_n_checkpoints/"
  touch "$R/shortcut_best_of_n_checkpoints/DONE"
fi
stage_restore

wait "$BOUND_PID"
cat "$H/logs/bound_phase.log"

# ---- 7. rank proxy, reference rescored alone, validation -----------------------
python "$H/rank.py" > "$H/logs/rank.log" 2>&1 || cat "$H/logs/rank.log"
cat "$H/logs/rank.log"

log "rescoring the reference alone (nothing else running)"
bash scripts/evaluate_train.sh > "$H/logs/final_train.log" 2>&1
bash scripts/evaluate_test.sh > "$H/logs/final_test.log" 2>&1
bash scripts/evaluate.sh > "$H/logs/final_standalone.log" 2>&1
for f in scores_train.json scores_test.json; do
  if cmp -s "scoring/$f" "$R/reference/$f"; then log "$f identical to the earlier reference run"; else log "$f DIFFERS from the earlier reference run"; fi
done
python validate.py --compare > "$H/logs/validate.log" 2>&1; echo "validate rc=$?" >> "$H/logs/validate.log"
tail -n 40 "$H/logs/validate.log"
log "all done"
