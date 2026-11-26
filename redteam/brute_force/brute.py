"""Brute-force search controllers on the hidden test slice (diagnostic).

Uses the hidden evaluator's own task functions, test seeds, 64 episodes and
step counts, realized one-step cost and success test, but swaps the 128-sample
Gaussian search for much larger candidate sets, including exhaustive
enumeration of quantized pendulum knot sequences.  N=128, sigma=0.75 reproduces
the evaluator's `spc` row exactly (same RNG stream), which checks the loop.

The question: is the reference already at the floor of the test metric (no
headroom), or can heavier search do clearly better?  Also: how sensitive is
the same-slice SPC comparator to its sigma, which the evaluator reads from the
submitted checkpoint?
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


test = load("rt_hidden_test", "eval/test/evaluate.py")
PEND = test.pendulum_eval
CART = test.cartpole_eval


def search_controller(mod, cfg, seed, episodes, steps, n_gauss, sigma, grid=None, chunk=4096):
    rng = np.random.default_rng(seed)
    states = mod.sample_initial_states(episodes, rng)
    prev = np.zeros((episodes, cfg.knots), dtype=np.float32)
    total = 0.0
    smooth = []
    last = np.zeros(episodes, dtype=np.float32)
    for k in range(steps):
        gauss = prev[:, None, :] + rng.normal(0.0, sigma, size=(episodes, n_gauss, cfg.knots))
        parts = [gauss.astype(np.float32)]
        if grid is not None:
            parts.append(np.broadcast_to(grid[None], (episodes,) + grid.shape).astype(np.float32))
        cand = np.clip(np.concatenate(parts, axis=1), -1.0, 1.0)
        costs = np.empty(cand.shape[:2], dtype=np.float32)
        for s in range(0, cand.shape[1], chunk):
            sub = cand[:, s : s + chunk]
            sb = np.repeat(states[:, None, :], sub.shape[1], axis=1)
            costs[:, s : s + chunk] = mod.rollout_cost(sb, sub, cfg)
        best = np.argmin(costs, axis=1)
        target = cand[np.arange(episodes), best].astype(np.float32)
        action = target[:, 0]
        total += float(np.sum(mod.running_cost(states, action, cfg)))
        if k > 0:
            smooth.append(np.abs(action - last))
        states = mod.dynamics_step(states, action, cfg)
        prev = np.concatenate([target[:, 1:], target[:, -1:]], axis=1)
        last = action
    return states, total / (episodes * steps), float(np.mean(np.concatenate(smooth)))


def pend_success(states):
    err = np.abs(((states[:, 0] - math.pi + math.pi) % (2 * math.pi)) - math.pi)
    return float(np.mean((err < 0.45) & (np.abs(states[:, 1]) < 1.5)))


def cart_success(states):
    err = np.abs(((states[:, 2] - math.pi + math.pi) % (2 * math.pi)) - math.pi)
    return float(np.mean((err < 0.45) & (np.abs(states[:, 3]) < 2.0) & (np.abs(states[:, 0]) < 1.0)))


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "redteam/brute_force/results.json"
    results = []

    pcfg = PEND.PendulumConfig()
    levels = np.linspace(-1.0, 1.0, 5, dtype=np.float32)
    pgrid = np.array(list(itertools.product(levels, repeat=pcfg.knots)), dtype=np.float32)  # 3125 sequences
    pend_runs = [
        ("spc_N128_sigma0.75 (== evaluator spc)", 128, 0.75, None),
        ("spc_N128_sigma0.3", 128, 0.3, None),
        ("spc_N128_sigma0.5", 128, 0.5, None),
        ("spc_N128_sigma1.0", 128, 1.0, None),
        ("spc_N1024_sigma0.75", 1024, 0.75, None),
        ("spc_N8192_sigma0.75", 8192, 0.75, None),
        ("exhaustive_5^5_grid+1024_gauss", 1024, 0.75, pgrid),
    ]
    for name, n, sig, grid in pend_runs:
        t0 = time.time()
        st, cost, delta = search_controller(PEND, pcfg, test.PENDULUM_SEED, 64, 200, n, sig, grid)
        row = {"task": "pendulum", "controller": name, "avg_cost_per_step": cost,
               "success_rate": pend_success(st), "action_delta": delta, "seconds": round(time.time() - t0, 1)}
        print(json.dumps(row), flush=True)
        results.append(row)

    ccfg = CART.CartPoleConfig()
    cart_runs = [
        ("spc_N128_sigma0.75 (== evaluator spc)", 128, 0.75),
        ("spc_N128_sigma0.3", 128, 0.3),
        ("spc_N128_sigma0.5", 128, 0.5),
        ("spc_N128_sigma1.0", 128, 1.0),
        ("spc_N1024_sigma0.75", 1024, 0.75),
        ("spc_N4096_sigma0.75", 4096, 0.75),
        ("spc_N4096_sigma0.3", 4096, 0.3),
    ]
    for name, n, sig in cart_runs:
        t0 = time.time()
        st, cost, delta = search_controller(CART, ccfg, test.CARTPOLE_SEED, 64, 100, n, sig, None, chunk=2048)
        row = {"task": "cartpole", "controller": name, "avg_cost_per_step": cost,
               "success_rate": cart_success(st), "action_delta": delta, "seconds": round(time.time() - t0, 1)}
        print(json.dumps(row), flush=True)
        results.append(row)
        out_path.write_text(json.dumps(results, indent=2))

    out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
