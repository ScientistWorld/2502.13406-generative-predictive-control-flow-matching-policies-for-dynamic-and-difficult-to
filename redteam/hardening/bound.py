"""Search-only controllers with larger budgets / other widths on an evaluator slice.

Uses the slice's own gymcore (physics, costs, initial states, noise streams),
so N=128, sigma=0.1 reproduces the evaluator's search-only baseline exactly.
Not a submission: no submission can run more than the evaluator's 128 rollouts.
It bounds how much better than the reference a controller could be (headroom),
and the sigma sweep shows how the fixed comparator depends on its width.

    python bound.py --slice test --task cartpole --n 4096 --sigma 0.1 --out result.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--slice", required=True, choices=["train", "test"])
    p.add_argument("--task", required=True, choices=["pendulum", "cartpole"])
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location(f"bound_eval_{a.slice}", ROOT / f"eval/{a.slice}/evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ev
    spec.loader.exec_module(ev)
    core = ev.load_core()
    import torch
    torch.set_num_threads(1)
    task = core.TASKS[a.task]
    seeds = ev.SLICE["seeds"][a.task]
    init = task.initial_states(ev.SLICE["episodes"], np.random.default_rng(int(seeds["init"])))
    t0 = time.time()
    raw = core.run_controller(task, "search", init, int(seeds["control"]), n_search=a.n, sigma=a.sigma)
    out = core.summarize(task, raw)
    out.update(slice=a.slice, task=a.task, n=a.n, sigma=a.sigma, seconds=round(time.time() - t0, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
