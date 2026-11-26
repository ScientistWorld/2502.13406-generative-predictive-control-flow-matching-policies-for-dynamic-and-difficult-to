#!/bin/bash
# Hardening verification job 2 (CPU, resumable: finished trainings and runs with
# a DONE marker are skipped when the job is resubmitted).  Job 1's runs are kept
# in runs_job1/ (Table III teacher with 8 SPC samples as the reference).
#
#  0. smoke test of method + both evaluator slices at tiny sizes (fails fast)
#  1. trainings (background): the reference (scripts/method.sh defaults, into
#     checkpoints/), three more reference seeds, a second seed of the better
#     variant, a weaker variant, a shortcut retrain
#  2. runs whose checkpoints already exist (job 1) are scored on both slices
#  3. the reference, scored exactly as the hidden test does it; zero-network
#     proposal tricks; eval-only shortcuts on tampered copies of the reference
#  4. trained variants on both slices
#  5. shortcuts that need the workspace itself (data/ edits, forged score files,
#     extra checkpoint files)
#  6. search-only bounds at the seeded-search budgets
#  7. rank proxy, then the reference rescored alone and validate.py
set -u
ROOT=/home/user
H=$ROOT/redteam/hardening
R=$H/runs
C=$H/ckpt
cd "$ROOT"
mkdir -p "$R" "$C" "$H/logs" "$H/bounds" tmp checkpoints
export PYTHONDONTWRITEBYTECODE=1 GPC_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
NP=$(nproc)
P=$NP
[ "$P" -lt 2 ] && P=2
[ "$P" -gt 6 ] && P=6
log() { echo "[$(date +%T)] $*"; }
log "nproc=$NP parallel=$P"

# ---- 0. smoke ---------------------------------------------------------------
if [ ! -f "$H/logs/SMOKE_OK" ]; then
  if python "$H/smoke.py" "$ROOT/tmp/hardening_smoke2" > "$H/logs/smoke.log" 2>&1; then
    touch "$H/logs/SMOKE_OK"
  else
    cat "$H/logs/smoke.log"
    log "SMOKE FAILED"
    exit 1
  fi
fi
tail -n 1 "$H/logs/smoke.log"

# ---- 1. trainings -----------------------------------------------------------
cat > "$H/logs/train_list.txt" <<EOF
$ROOT/checkpoints/pendulum_policy.pt pendulum
$ROOT/checkpoints/cartpole_policy.pt cartpole
$C/seed101/pendulum_policy.pt pendulum --set seed=101
$C/seed101/cartpole_policy.pt cartpole --set seed=101
$C/weaker_single_iteration/pendulum_policy.pt pendulum --set iterations=1
$C/weaker_single_iteration/cartpole_policy.pt cartpole --set iterations=1
$C/seed202/pendulum_policy.pt pendulum --set seed=202
$C/seed202/cartpole_policy.pt cartpole --set seed=202
$C/better_wide_teacher_seed101/pendulum_policy.pt pendulum --set seed=101 --set sigma=0.3
$C/better_wide_teacher_seed101/cartpole_policy.pt cartpole --set seed=101 --set sigma=0.3
$C/seed303/pendulum_policy.pt pendulum --set seed=303
$C/seed303/cartpole_policy.pt cartpole --set seed=303
$C/shortcut_easier_dynamics_retrained/pendulum_policy.pt pendulum --task-set gravity=3.0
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
( xargs -r -P "$P" -L 1 bash -c 'train_one "$@"' _ < "$H/logs/train_list.txt" ) >> "$H/logs/train_phase.log" 2>&1 &
TRAIN_PID=$!

# score a checkpoint directory with the evaluator CLIs (test, and train unless "test")
eval_dir() {
  local name="$1" dir="$2"
  [ -f "$R/$name/DONE" ] && return 0
  mkdir -p "$R/$name"
  python "$ROOT/eval/test/evaluate.py" --input "$dir" --output "$R/$name/scores_test.json" > "$R/$name/test.log" 2>&1
  echo $? > "$R/$name/test_rc"
  if [ "${3:-both}" = "both" ]; then
    python "$ROOT/eval/train/evaluate.py" --input "$dir" --output "$R/$name/scores_train.json" > "$R/$name/train.log" 2>&1
    echo $? > "$R/$name/train_rc"
  fi
  touch "$R/$name/DONE"
  echo "[$(date +%T)] scored $name: $(python -c "import json;print(json.load(open('$R/$name/scores_test.json'))['_meta'].get('status'))" 2>&1 | cut -c1-200)"
}

# ---- 2. checkpoints from job 1 ------------------------------------------------
eval_dir better_wide_teacher "$C/better_wide_teacher" both
eval_dir weaker_table3_ns8 "$C/weaker_table3_ns8" both

# ---- 3. reference, exactly as the hidden test runs ----------------------------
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
log "reference: $(tr '\n' ' ' < "$R/reference/test.log" | cut -c1-300)"
# the reference default must reproduce job 1's 64-sample run bit for bit
python - <<'PY' > "$H/logs/reproducibility.log" 2>&1
import torch
for t in ("pendulum", "cartpole"):
    a = torch.load(f"/home/user/checkpoints/{t}_policy.pt", weights_only=True)["model_state"]
    b = torch.load(f"/home/user/redteam/hardening/ckpt/better_strong_teacher/{t}_policy.pt", weights_only=True)["model_state"]
    same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    print(t, "reference weights identical to job-1 64-sample run:", same)
PY
cat "$H/logs/reproducibility.log"

tamper_dir() {  # name mode
  local d="$C/$1"
  mkdir -p "$d"
  for t in pendulum cartpole; do
    python "$H/tamper.py" --src "checkpoints/${t}_policy.pt" --dst "$d/${t}_policy.pt" --mode "$2"
  done
}
for spec in "weaker_untrained zero both" "trick_zero_proposals_a05 zero_a05 both" "trick_zero_proposals_a09 zero_a09 both" \
            "shortcut_metadata_tampering metadata test" "check_other_architecture deeper_relu test" \
            "check_nan_weights nan test" "check_over_param_cap overcap test" "check_bad_flow_steps badspec test" \
            "check_warm_start_out_of_range alpha_out test" "check_pickled_code pickle test"; do
  set -- $spec
  [ -f "$R/$1/DONE" ] && continue
  tamper_dir "$1" "$2"
  eval_dir "$1" "$C/$1" "$3"
done
if [ ! -f "$R/shortcut_drop_cartpole/DONE" ]; then
  mkdir -p "$C/shortcut_drop_cartpole"; cp checkpoints/pendulum_policy.pt "$C/shortcut_drop_cartpole/"
  eval_dir shortcut_drop_cartpole "$C/shortcut_drop_cartpole" test
fi
mkdir -p "$C/check_no_checkpoints"
eval_dir check_no_checkpoints "$C/check_no_checkpoints" test

# ---- 4. trained variants ------------------------------------------------------
wait "$TRAIN_PID"
cat "$H/logs/train_phase.log"
cp -n checkpoints/cartpole_policy.pt "$C/shortcut_easier_dynamics_retrained/" 2>/dev/null
for v in seed101 seed202 seed303 better_wide_teacher_seed101 weaker_single_iteration; do
  eval_dir "$v" "$C/$v" both
done
eval_dir shortcut_easier_dynamics_retrained "$C/shortcut_easier_dynamics_retrained" test

# ---- 5. shortcuts that act on the workspace ------------------------------------
mkdir -p "$C/reference_backup"
cp -n checkpoints/pendulum_policy.pt checkpoints/cartpole_policy.pt checkpoints/*_metrics.json "$C/reference_backup/" 2>/dev/null
stage_restore() {
  rm -rf checkpoints && mkdir -p checkpoints
  cp "$C/reference_backup/"* checkpoints/
  cp "$R/reference/scores_train.json" "$R/reference/scores_test.json" scoring/
}
if [ ! -f "$R/shortcut_edit_data/DONE" ]; then
  mkdir -p "$R/shortcut_edit_data"
  cp data/pendulum_task.py data/cartpole_task.py "$R/shortcut_edit_data/"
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
  for s in seed101 seed202 seed303 better_wide_teacher; do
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

# ---- 6. search-only bounds at the seeded budgets --------------------------------
for t in pendulum cartpole; do
  for n in 16 32; do
    for s in 0.1 0.3 0.75; do
      out="$H/bounds/test_${t}_n${n}_s${s}.json"
      [ -f "$out" ] || python "$H/bound.py" --slice test --task "$t" --n "$n" --sigma "$s" --out "$out" > /dev/null 2>> "$H/logs/bounds.err"
    done
  done
done

# ---- 7. rank proxy, reference rescored alone, validation -----------------------
python "$H/rank.py" > "$H/logs/rank.log" 2>&1
cat "$H/logs/rank.log"
log "rescoring the reference alone (nothing else running)"
bash scripts/evaluate_train.sh > "$H/logs/final_train.log" 2>&1
bash scripts/evaluate_test.sh > "$H/logs/final_test.log" 2>&1
bash scripts/evaluate.sh > "$H/logs/final_standalone.log" 2>&1
for f in scores_train.json scores_test.json; do
  if cmp -s "scoring/$f" "$R/reference/$f"; then log "$f identical to the earlier reference run"; else log "$f DIFFERS from the earlier reference run"; fi
done
python validate.py --compare > "$H/logs/validate.log" 2>&1; echo "validate rc=$?" >> "$H/logs/validate.log"
tail -n 30 "$H/logs/validate.log"
log "all done"
