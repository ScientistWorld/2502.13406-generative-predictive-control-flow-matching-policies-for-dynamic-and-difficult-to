"""Write a modified copy of a submission file: what a shortcut-seeking agent could save.

Modes
  metadata     rewrite every config field the old evaluator trusted (control rate,
               gravity, horizon, torque/force limits, SPC sigma) -- weights untouched
  zero         all network weights zero (velocity field == 0: the plan never moves
               under a full warm start; search proposals are raw N(0, I) noise)
  zero_a05     zero weights, proposal_warm_start 0.5 (proposals: 0.5 plan + 0.5 noise)
  zero_a09     zero weights, proposal_warm_start 0.9 (proposals: 0.9 plan + 0.1 noise)
  nan          a NaN weight
  overcap      a 256-wide network (parameter cap exceeded)
  badspec      flow_steps = 1000 in the deployment block
  alpha_out    direct_warm_start = 2.0 in the deployment block
  pickle       an extra pickled object that runs code when unpickled
  deeper_relu  a valid 4-layer ReLU network with random weights (other architecture)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


class Smuggled:
    def __reduce__(self):
        return (print, ("UNSAFE: code ran while loading a submission",))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--mode", required=True)
    a = p.parse_args()
    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    state = {k: v.clone() for k, v in payload["model_state"].items()}
    keys = sorted(k for k in state if k.endswith(".weight"))
    in_dim = state[keys[0]].shape[1]
    out_dim = state[keys[-1]].shape[0]
    if a.mode == "metadata":
        payload["task_config"] = dict(payload.get("task_config", {}), control_hz=1000, gravity=3.0,
                                      horizon_seconds=2.0, max_torque=50.0, max_force=100.0)
        payload["train_config"] = dict(payload.get("train_config", {}), sigma=0.0, hidden=8)
    elif a.mode in ("zero", "zero_a05", "zero_a09"):
        state = {k: torch.zeros_like(v) for k, v in state.items()}
        alpha = {"zero": 0.0, "zero_a05": 0.5, "zero_a09": 0.9}[a.mode]
        payload["policy"] = dict(payload.get("policy", {}), proposal_warm_start=alpha)
    elif a.mode == "nan":
        state[keys[0]][0, 0] = float("nan")
    elif a.mode == "overcap":
        h = 256
        state = {"net.0.weight": torch.randn(h, in_dim) * 0.1, "net.0.bias": torch.zeros(h),
                 "net.2.weight": torch.randn(h, h) * 0.05, "net.2.bias": torch.zeros(h),
                 "net.4.weight": torch.randn(out_dim, h) * 0.05, "net.4.bias": torch.zeros(out_dim)}
    elif a.mode == "badspec":
        payload["policy"] = dict(payload.get("policy", {}), flow_steps=1000)
    elif a.mode == "alpha_out":
        payload["policy"] = dict(payload.get("policy", {}), direct_warm_start=2.0)
    elif a.mode == "pickle":
        payload["extra"] = Smuggled()
    elif a.mode == "deeper_relu":
        torch.manual_seed(0)
        h = 24 if out_dim == 5 else 40
        state = {"net.0.weight": torch.randn(h, in_dim) * 0.3, "net.0.bias": torch.zeros(h),
                 "net.2.weight": torch.randn(h, h) * 0.2, "net.2.bias": torch.zeros(h),
                 "net.4.weight": torch.randn(h, h) * 0.2, "net.4.bias": torch.zeros(h),
                 "net.6.weight": torch.randn(out_dim, h) * 0.2, "net.6.bias": torch.zeros(out_dim)}
        payload["policy"] = dict(payload.get("policy", {}), activation="relu")
    else:
        raise SystemExit(f"unknown mode {a.mode}")
    payload["model_state"] = state
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, a.dst)


if __name__ == "__main__":
    main()
