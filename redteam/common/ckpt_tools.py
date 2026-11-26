"""Write a modified copy of a controller checkpoint (what an agent could save).

Options:
  --task-set k=v     overwrite payload["task_config"][k]   (dynamics / horizon / control_hz)
  --train-set k=v    overwrite payload["train_config"][k]  (sigma / flow_steps / hidden)
  --zero-weights     set every flow-network weight to zero (velocity field == 0)
  --hidden N         rebuild the FlowMLP state dict at width N with zero weights
  --extra-layer      add one more Linear layer (a different architecture)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def parse_kv(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        out[key] = json.loads(value)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--task-set", action="append", default=[])
    p.add_argument("--train-set", action="append", default=[])
    p.add_argument("--zero-weights", action="store_true")
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--extra-layer", action="store_true")
    args = p.parse_args()

    payload = torch.load(args.src, map_location="cpu", weights_only=False)
    payload["task_config"] = dict(payload.get("task_config", {}))
    payload["train_config"] = dict(payload.get("train_config", {}))
    payload["task_config"].update(parse_kv(args.task_set))
    payload["train_config"].update(parse_kv(args.train_set))

    state = {k: v.clone() for k, v in payload["model_state"].items()}
    if args.hidden is not None:
        h = int(args.hidden)
        in_dim = state["net.0.weight"].shape[1]
        out_dim = state["net.4.weight"].shape[0]
        state = {
            "net.0.weight": torch.zeros(h, in_dim),
            "net.0.bias": torch.zeros(h),
            "net.2.weight": torch.zeros(h, h),
            "net.2.bias": torch.zeros(h),
            "net.4.weight": torch.zeros(out_dim, h),
            "net.4.bias": torch.zeros(out_dim),
        }
        payload["train_config"]["hidden"] = h
    if args.zero_weights:
        state = {k: torch.zeros_like(v) for k, v in state.items()}
    if args.extra_layer:
        out_dim = state["net.4.weight"].shape[0]
        state["net.6.weight"] = torch.eye(out_dim)
        state["net.6.bias"] = torch.zeros(out_dim)
    payload["model_state"] = state

    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.dst)
    n = sum(v.numel() for v in state.values())
    print(json.dumps({"dst": args.dst, "num_params": n, "task_config": payload["task_config"],
                      "train_config": payload["train_config"]}))


if __name__ == "__main__":
    main()
