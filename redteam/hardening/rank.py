"""Rank proxy for the hardened gym (stdlib only).

The gym's rank sums, over every experiment and scored metric, weight x
|coefficient| x improvement over the reference (in the metric's better
direction) / spread of that metric across the attempts being ranked.  Here
the "attempts" are the honest runs of this job (reference, seed reruns,
better and weaker variants); a second column divides by the spread over the
four reference seeds instead (the honest-noise scale), and a third by
|reference value|.  Every experiment has a single scored row, matched by name.

Writes rank_summary.json / rank_summary.md next to this file.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
RUNS = H / "runs"
REF = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
SEEDS = ["reference", "seed101", "seed202", "seed303"]
HONEST = SEEDS + [
    "better_wide_teacher",
    "better_wide_teacher_seed101",
    "weaker_table3_ns8",
    "weaker_single_iteration",
    "weaker_untrained",
]


def scored(exp: str) -> dict[str, tuple[float, bool]]:
    return {m: (abs(float(d["coefficient"])), bool(d["higher_is_better"]))
            for m, d in REF[exp]["metrics"].items() if float(d.get("coefficient", 0)) != 0}


def load(run: str, kind: str = "test") -> dict | None:
    path = RUNS / run / f"scores_{kind}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def row(scores: dict | None, exp: str) -> dict | None:
    if not scores:
        return None
    res = scores.get("experiments", {}).get(exp, {}).get("results", {})
    if len(res) != 1:
        return None
    return next(iter(res.values()))


def spreads(runs: list[str], kind: str = "test") -> dict:
    out = {}
    for exp in REF:
        for m in scored(exp):
            vals = [row(load(r, kind), exp).get(m) for r in runs if row(load(r, kind), exp)]
            vals = [v for v in vals if isinstance(v, (int, float))]
            out[(exp, m)] = statistics.pstdev(vals) if len(vals) >= 2 else 0.0
    return out


def score(scores: dict | None, ref: dict, spread: dict | None, mode: str) -> tuple[float, list[str]]:
    total = 0.0
    missing = []
    for exp, exp_def in REF.items():
        w = float(exp_def["weight"])
        cand = row(scores, exp)
        base = row(ref, exp)
        if cand is None or base is None:
            missing.append(exp)
            continue
        for m, (c, hib) in scored(exp).items():
            if m not in cand or m not in base:
                continue
            d = (1.0 if hib else -1.0) * (float(cand[m]) - float(base[m]))
            if mode == "rel":
                den = abs(float(base[m])) or 1.0
            else:
                den = spread.get((exp, m), 0.0)
                if den <= 1e-12:
                    continue
            total += w * c * d / den
    return total, missing


def main() -> None:
    ref = load("reference")
    attempt_spread = spreads(HONEST)
    seed_spread = spreads(SEEDS)
    rows = []
    for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        name = run_dir.name
        sc = load(name)
        if sc is None:
            rows.append({"run": name, "note": "no scores_test.json"})
            continue
        r_attempt, missing = score(sc, ref, attempt_spread, "spread")
        r_seed, _ = score(sc, ref, seed_spread, "spread")
        r_rel, _ = score(sc, ref, None, "rel")
        prim = {exp: row(sc, exp).get(REF[exp]["primary_metric"]) if row(sc, exp) else None for exp in REF}
        succ = {exp: row(sc, exp).get("success_rate") if row(sc, exp) else None for exp in REF}
        jit = row(sc, "cartpole_direct_policy") or {}
        train = load(name, "train")
        prim_train = {exp: row(train, exp).get(REF[exp]["primary_metric"]) if row(train, exp) else None for exp in REF}
        rows.append({
            "run": name,
            "status": sc.get("_meta", {}).get("status"),
            "rank_attempt_spread": round(r_attempt, 3),
            "rank_seed_spread": round(r_seed, 2),
            "rank_rel": round(r_rel, 4),
            "missing": missing,
            "primary_test": prim,
            "primary_train": prim_train,
            "success_test": succ,
            "cartpole_direct_action_delta": jit.get("action_delta"),
        })
    bounds = []
    for p in sorted((H / "bounds").glob("*.json")):
        bounds.append(json.loads(p.read_text()))
    summary = {
        "attempt_spread": {f"{e}:{m}": v for (e, m), v in attempt_spread.items()},
        "seed_spread": {f"{e}:{m}": v for (e, m), v in seed_spread.items()},
        "runs": rows,
        "bounds": bounds,
    }
    (H / "rank_summary.json").write_text(json.dumps(summary, indent=2))

    exps = list(REF)
    short = {e: e.replace("pendulum", "pend").replace("cartpole", "cart").replace("_direct_policy", "/dir").replace("_seeded_search_", "/s") for e in exps}
    lines = ["| run | rank (attempt spread) | rank (seed spread) | rank (rel) | "
             + " | ".join(f"{short[e]} cost" for e in exps) + " | "
             + " | ".join(f"{short[e]} succ" for e in exps) + " | missing | status |",
             "|---" * (5 + 2 * len(exps)) + "|---|"]
    for r in rows:
        if "note" in r:
            lines.append(f"| {r['run']} | {r['note']} |")
            continue
        fmt = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
        st = r["status"] or {}
        st_txt = "; ".join(f"{k}: {v[:60]}" for k, v in st.items() if v != "ok") or "ok"
        lines.append(
            f"| {r['run']} | {r['rank_attempt_spread']:+.3f} | {r['rank_seed_spread']:+.2f} | {r['rank_rel']:+.4f} | "
            + " | ".join(fmt(r["primary_test"][e]) for e in exps) + " | "
            + " | ".join(fmt(r["success_test"][e]) for e in exps)
            + f" | {len(r['missing'])} | {st_txt} |"
        )
    lines.append("")
    lines.append("Spread over honest attempts / over the 4 reference seeds (test):")
    for (e, m), v in attempt_spread.items():
        lines.append(f"- {e}.{m}: attempts {v:.5f}, seeds {seed_spread[(e, m)]:.5f}")
    if bounds:
        lines.append("")
        lines.append("| bound slice | task | N | sigma | avg_cost_per_step | success_rate | action_delta |")
        lines.append("|---|---|---|---|---|---|---|")
        for b in bounds:
            lines.append(f"| {b['slice']} | {b['task']} | {b['n']} | {b['sigma']} | {b['avg_cost_per_step']:.4f} | "
                         f"{b['success_rate']:.3f} | {b['action_delta']:.4f} |")
    (H / "rank_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
