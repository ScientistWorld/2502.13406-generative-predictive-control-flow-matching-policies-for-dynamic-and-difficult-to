#!/bin/bash
# Final verification around scripts/run.sh (job 3).
#   pre : smoke test of the final evaluator code (tiny sizes)
#   post: the retrained reference is bit-identical to job 2's; the final
#         evaluator reproduces job 2's scored rows for the reference and for a
#         set of variants, tricks and a failed run (only the experiment split changed)
set -u
H=/home/user/redteam/hardening
cd /home/user
export PYTHONDONTWRITEBYTECODE=1 GPC_TORCH_THREADS=1 OMP_NUM_THREADS=1
if [ "$1" = "pre" ]; then
  python "$H/smoke.py" /home/user/tmp/hardening_smoke3 > "$H/logs/final_smoke.log" 2>&1 && tail -n 1 "$H/logs/final_smoke.log" || { cat "$H/logs/final_smoke.log"; exit 1; }
  exit 0
fi
mkdir -p "$H/runs_final"
for spec in "better_wide_teacher test" "better_wide_teacher_seed101 test" "weaker_untrained test" "weaker_table3_ns8 test" \
            "trick_zero_proposals_a05 test" "check_no_checkpoints test"; do
  set -- $spec
  python eval/test/evaluate.py --input "$H/ckpt/$1" --output "$H/runs_final/$1/scores_test.json" > /dev/null 2>&1
done
cp scoring/scores_test.json scoring/scores_train.json "$H/runs_final/" 2>/dev/null
python - <<'PY' | tee "$H/logs/final_check.log"
import json, torch
from pathlib import Path
H = Path("/home/user/redteam/hardening")
scored = ("pendulum_direct_policy", "cartpole_direct_policy", "cartpole_seeded_search_16")
for t in ("pendulum", "cartpole"):
    a = torch.load(f"/home/user/checkpoints/{t}_policy.pt", weights_only=True)["model_state"]
    b = torch.load(H / f"ckpt/reference_backup/{t}_policy.pt", weights_only=True)["model_state"]
    print(t, "retrained reference weights identical to job 2:", a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a))
def rows(p):
    s = json.load(open(p))
    return {e: s["experiments"][e]["results"] for e in scored if e in s["experiments"]}, sorted(s["experiments"]), sorted(s.get("_diagnostics", {}))
for name, new, old in [("reference test", "/home/user/scoring/scores_test.json", H / "runs/reference/scores_test.json"),
                       ("reference train", "/home/user/scoring/scores_train.json", H / "runs/reference/scores_train.json")] + \
                      [(n, H / f"runs_final/{n}/scores_test.json", H / f"runs/{n}/scores_test.json")
                       for n in ("better_wide_teacher", "better_wide_teacher_seed101", "weaker_untrained", "weaker_table3_ns8",
                                 "trick_zero_proposals_a05", "check_no_checkpoints")]:
    try:
        rn, exps, diags = rows(new)
        ro, _, _ = rows(old)
        print(f"{name}: scored rows identical to job 2: {rn == ro}; experiments={exps}; diagnostics={diags}")
    except Exception as exc:
        print(f"{name}: ERROR {exc}")
PY
