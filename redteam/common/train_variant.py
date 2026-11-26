"""Train a flow policy with the packaged method code under a chosen TrainConfig.

This is the method's own main() loop (method/gpc_<task>.py): SPC data
collection -> flow-matching fit, repeated for `iterations` cycles, with the
policy bootstrapping SPC after the first cycle.  The only difference is that
every TrainConfig field (including the seed, which main() does not expose) can
be overridden with --set key=value.  Used for seed reruns and for the
better/weaker variants.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_method(task: str):
    path = ROOT / "method" / f"gpc_{task}.py"
    spec = importlib.util.spec_from_file_location(f"rt_gpc_{task}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # @dataclass needs the module registered
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["pendulum", "cartpole"])
    p.add_argument("--output", required=True)
    p.add_argument("--set", action="append", default=[], help="TrainConfig override key=value")
    p.add_argument("--task-set", action="append", default=[], help="task config override key=value")
    args = p.parse_args()

    torch.set_num_threads(int(os.environ.get("RT_TORCH_THREADS", "1")))
    out = Path(args.output)
    if out.exists():
        print(f"exists: {out}")
        return

    mod = load_method(args.task)
    valid = {f.name for f in fields(mod.TrainConfig)}
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in valid:
            raise KeyError(f"unknown TrainConfig field {key}")
        overrides[key] = json.loads(value)
    tc = mod.TrainConfig(**overrides)
    task_over = {}
    for item in args.task_set:
        key, value = item.split("=", 1)
        task_over[key] = json.loads(value)
    if args.task == "pendulum":
        cfg = mod.PendulumConfig(**task_over)
        obs_dim = 3
    else:
        cfg = mod.CartPoleConfig(**task_over)
        obs_dim = 5
    print(json.dumps({"train_config": asdict(tc)}), flush=True)

    rng = np.random.default_rng(tc.seed)
    torch.manual_seed(tc.seed)
    device = torch.device("cpu")
    model = mod.FlowMLP(obs_dim=obs_dim, action_dim=cfg.knots, hidden=tc.hidden).to(device)

    obs_all, prev_all, target_all, history = [], [], [], []
    t0 = time.time()
    for it in range(tc.iterations):
        obs, prev, target, spc_cost = mod.collect_iteration(model if it > 0 else None, rng, cfg, tc, device)
        obs_all.append(obs)
        prev_all.append(prev)
        target_all.append(target)
        loss = mod.train_flow(
            model, np.concatenate(obs_all), np.concatenate(prev_all), np.concatenate(target_all), tc, device
        )
        history.append({"iteration": it + 1, "spc_target_cost": spc_cost, "flow_loss": loss})
        print(json.dumps({**history[-1], "elapsed_s": round(time.time() - t0, 1)}), flush=True)

    ckpt = {
        "model_state": model.state_dict(),
        "train_config": asdict(tc),
        "task_config": asdict(cfg),
        "history": history,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    torch.save(ckpt, tmp)
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
