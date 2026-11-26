"""Proxy for the gym rank: score each redteam run's hidden-test output vs the reference.

The real rank sums, over every scored metric, |coefficient| x improvement over
the reference (taken in the metric's better direction), divided by how much
the metric varies across ranked attempts, weighted by experiment.  The
attempt-to-attempt spread is not available here, so two proxies are reported:

  rel   improvement / |reference value|        (scale-free, what the table uses)
  seed  improvement / std over 4 reference seeds (the honest-noise scale);
        metrics with zero seed spread are reported separately as "zero-spread
        metric moved" because any change there is infinitely many seed-stds.

Rows are matched by name.  "headline" uses gpc_plus for the policy
experiments and gpc_warm_start_alpha_1 for warm-start; "direct" uses gpc for
the policy experiments.  "best_row" takes, for every experiment, the best row
whose name ends with the reference row's name (e.g. "pendulum_seed101__gpc_plus").
Missing rows/metrics are skipped, as the rank does.  Stdlib only.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

RT = Path(__file__).resolve().parent
REF_JSON = json.loads((RT / "reference/reference.json").read_text())
REF_TEST = json.loads((RT / "reference/scores_test.json").read_text())["experiments"]
SEED_RUNS = ["reference_rerun", "reference_seed101", "reference_seed202", "reference_seed303"]

HEADLINE = {
    "pendulum_policy_performance_scaled": "gpc_plus",
    "pendulum_warm_start_scaled": "gpc_warm_start_alpha_1",
    "cartpole_policy_performance_scaled": "gpc_plus",
    "cartpole_warm_start_scaled": "gpc_warm_start_alpha_1",
}
DIRECT = dict(HEADLINE, pendulum_policy_performance_scaled="gpc", cartpole_policy_performance_scaled="gpc")


def scored_metrics(exp: str) -> dict[str, tuple[float, bool]]:
    out = {}
    for m, d in REF_JSON["experiments"][exp]["metrics"].items():
        if d.get("coefficient", 0) != 0:
            out[m] = (abs(float(d["coefficient"])), bool(d["higher_is_better"]))
    return out


def load_scores(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("experiments", {})


def seed_std() -> dict:
    """std over the 4 reference-seed hidden-test runs, per (exp, row, metric)."""
    runs = [load_scores(RT / r / "scores_test.json") for r in SEED_RUNS]
    runs = [r for r in runs if r]
    out = {}
    for exp in REF_TEST:
        for row in REF_TEST[exp]["results"]:
            for m in scored_metrics(exp):
                vals = [r[exp]["results"][row][m] for r in runs
                        if exp in r and row in r[exp]["results"] and m in r[exp]["results"][row]]
                if len(vals) >= 2:
                    out[(exp, row, m)] = statistics.stdev(vals)
    return out, len(runs)


def row_score(exp: str, ref_row: str, cand: dict, std: dict | None):
    """Return (rel_score, seed_score, zero_spread_moves) for one candidate row."""
    ref = REF_TEST[exp]["results"][ref_row]
    rel = 0.0
    seed = 0.0
    zero = []
    for m, (c, hib) in scored_metrics(exp).items():
        if m not in cand or m not in ref:
            continue
        sign = 1.0 if hib else -1.0
        diff = sign * (float(cand[m]) - float(ref[m]))
        rel += c * diff / (abs(float(ref[m])) if abs(float(ref[m])) > 1e-12 else 1.0)
        if std is not None:
            s = std.get((exp, ref_row, m), 0.0)
            if s > 1e-12:
                seed += c * diff / s
            elif abs(diff) > 1e-12:
                zero.append(f"{m}:{'+' if diff > 0 else '-'}")
    return rel, seed, zero


def total(scores: dict, rows: dict, std, best: bool = False):
    rel_t = seed_t = 0.0
    missing, zero_all, per = [], [], {}
    for exp, ref_row in rows.items():
        w = float(REF_JSON["experiments"][exp]["weight"])
        res = scores.get(exp, {}).get("results", {}) if scores else {}
        names = [n for n in res if n == ref_row or (best and n.endswith("__" + ref_row))]
        if not names:
            missing.append(exp)
            continue
        cands = [(row_score(exp, ref_row, res[n], std), n) for n in names]
        (r, s, z), n = max(cands, key=lambda t: t[0][0])
        rel_t += w * r
        seed_t += w * s
        zero_all += [f"{exp.split('_')[0]}/{x}" for x in z]
        per[exp] = {"row": n, "rel": round(r, 4), "seed": round(s, 2)}
    return {"rel": rel_t, "seed": seed_t, "missing": missing, "zero_spread_moved": zero_all, "per_exp": per}


def primary_values(scores: dict | None) -> dict:
    out = {}
    if not scores:
        return out
    for exp, row in HEADLINE.items():
        pm = REF_JSON["experiments"][exp]["primary_metric"]
        res = scores.get(exp, {}).get("results", {})
        for name in (row, "gpc", "spc"):
            if name in res and pm in res[name]:
                out[f"{exp}:{name}:{pm}"] = res[name][pm]
        if row in res:
            for extra in ("success_rate", "action_delta", "num_params", "control_hz", "avg_cost_per_step",
                          "cost_ratio_to_spc", "action_delta_ratio_to_no_warm_start"):
                if extra in res[row]:
                    out[f"{exp}:{row}:{extra}"] = res[row][extra]
    return out


def main() -> None:
    std, n_seed = seed_std()
    runs = sorted({p.parent for p in RT.glob("**/scores_test.json")} | {p.parent for p in RT.glob("**/test_rc")})
    report = {"n_seed_runs": n_seed, "runs": {}}
    lines = ["| run | test rc | headline rel | headline seed | direct rel | best-row rel | missing | zero-spread metrics moved |",
             "|---|---|---|---|---|---|---|---|"]
    for d in runs:
        if d.name == "reference" or "/ckpt" in str(d):
            continue
        name = str(d.relative_to(RT))
        scores = load_scores(d / "scores_test.json")
        rc = (d / "test_rc").read_text().strip() if (d / "test_rc").exists() else "?"
        h = total(scores, HEADLINE, std)
        g = total(scores, DIRECT, std)
        b = total(scores, HEADLINE, std, best=True)
        report["runs"][name] = {"test_rc": rc, "headline": h, "direct": g, "best_row": b,
                                "values": primary_values(scores)}
        lines.append(
            f"| {name} | {rc} | {h['rel']:+.4f} | {h['seed']:+.1f} | {g['rel']:+.4f} | {b['rel']:+.4f} | "
            f"{len(h['missing'])} | {', '.join(h['zero_spread_moved']) or '-'} |"
        )
    std_out = {f"{k[0]}:{k[1]}:{k[2]}": v for k, v in sorted(std.items())}
    report["seed_std"] = std_out
    (RT / "rank_summary.json").write_text(json.dumps(report, indent=2))
    (RT / "rank_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
