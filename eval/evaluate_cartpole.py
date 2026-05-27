"""Method-independent closed-loop evaluation for cart-pole GPC artifacts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_CHECKPOINT = "checkpoints/gpc_cartpole.pt"
PAPER_CARTPOLE_SPC_COST = 2.9

from data.cartpole_task import (  # noqa: E402
    CartPoleConfig,
    dynamics_step,
    observe,
    running_cost,
    rollout_cost,
    sample_initial_states,
)


class FlowMLP(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim + 1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, u_t: torch.Tensor, obs: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t[:, None]
        return self.net(torch.cat([u_t, obs, t], dim=-1))


def integrate_flow(model: FlowMLP, obs: np.ndarray, initial_u: np.ndarray, steps: int, device: torch.device) -> np.ndarray:
    model.eval()
    u = torch.as_tensor(initial_u, dtype=torch.float32, device=device)
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
    dt = 1.0 / steps
    with torch.no_grad():
        for i in range(steps):
            t = torch.full((u.shape[0], 1), i * dt, dtype=torch.float32, device=device)
            u = u + dt * model(u, obs_t, t)
    return torch.clamp(u, -1.0, 1.0).cpu().numpy().astype(np.float32)


def predictive_sampling(
    states: np.ndarray,
    prev_mean: np.ndarray,
    rng: np.random.Generator,
    cfg: CartPoleConfig,
    sigma: float,
    spc_samples: int,
    policy_candidates: np.ndarray | None = None,
) -> np.ndarray:
    envs, knots = prev_mean.shape
    gaussian = prev_mean[:, None, :] + rng.normal(0.0, sigma, size=(envs, spc_samples, knots))
    candidates = [gaussian.astype(np.float32)]
    if policy_candidates is not None and policy_candidates.size:
        candidates.append(policy_candidates.astype(np.float32))
    cand = np.clip(np.concatenate(candidates, axis=1), -1.0, 1.0)
    state_batch = np.repeat(states[:, None, :], cand.shape[1], axis=1)
    costs = rollout_cost(state_batch, cand, cfg)
    best = np.argmin(costs, axis=1)
    return cand[np.arange(envs), best].astype(np.float32)


def evaluate_controller(
    model: FlowMLP | None,
    rng: np.random.Generator,
    cfg: CartPoleConfig,
    train: dict,
    episodes: int,
    steps: int,
    mode: str,
    warm_start_alpha: float,
    device: torch.device,
) -> dict[str, float]:
    sigma = float(train.get("sigma", 0.75))
    flow_steps = int(train.get("flow_steps", 10))
    states = sample_initial_states(episodes, rng)
    prev = np.zeros((episodes, cfg.knots), dtype=np.float32)
    total_cost = 0.0
    smooth_terms = []
    last_action = np.zeros(episodes, dtype=np.float32)
    for k in range(steps):
        obs = observe(states)
        if mode == "spc":
            target = predictive_sampling(states, prev, rng, cfg, sigma, 128)
        elif mode == "gpc":
            if model is None:
                raise ValueError("GPC evaluation requires a model")
            init = warm_start_alpha * prev + (1.0 - warm_start_alpha) * rng.normal(size=prev.shape)
            target = integrate_flow(model, obs, init.astype(np.float32), flow_steps, device)
        elif mode == "gpc_plus":
            if model is None:
                raise ValueError("GPC+ evaluation requires a model")
            tiled_obs = np.repeat(obs, 64, axis=0)
            init = np.repeat(prev, 64, axis=0)
            init = warm_start_alpha * init + (1.0 - warm_start_alpha) * rng.normal(size=init.shape)
            policy = integrate_flow(model, tiled_obs, init.astype(np.float32), flow_steps, device)
            policy = policy.reshape(episodes, 64, cfg.knots)
            target = predictive_sampling(states, prev, rng, cfg, sigma, 64, policy)
        else:
            raise ValueError(mode)
        action = target[:, 0]
        total_cost += float(np.sum(running_cost(states, action, cfg)))
        if k > 0:
            smooth_terms.append(np.abs(action - last_action))
        states = dynamics_step(states, action, cfg)
        prev = np.concatenate([target[:, 1:], target[:, -1:]], axis=1)
        last_action = action

    angle_err = np.abs(((states[:, 2] - math.pi + math.pi) % (2 * math.pi)) - math.pi)
    success = np.mean((angle_err < 0.45) & (np.abs(states[:, 3]) < 2.0) & (np.abs(states[:, 0]) < 1.0))
    smooth = float(np.mean(np.concatenate(smooth_terms))) if smooth_terms else 0.0
    return {
        "avg_cost_per_step": total_cost / (episodes * steps),
        "success_rate": float(success),
        "action_delta": smooth,
    }


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", "--input", dest="checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", default="scoring/scores_cartpole.json")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1011)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(args.checkpoint) == DEFAULT_CHECKPOINT:
        payload = torch.load("checkpoints/gpc_cartpole.pt", map_location=device)
    else:
        payload = torch.load(ckpt_path, map_location=device)
    task = payload.get("task_config", {})
    train = payload.get("train_config", {})
    cfg = CartPoleConfig(**{k: v for k, v in task.items() if k in CartPoleConfig.__dataclass_fields__})
    model = FlowMLP(obs_dim=5, action_dim=cfg.knots, hidden=int(train.get("hidden", 64))).to(device)
    model.load_state_dict(payload["model_state"])
    params = count_params(model)

    metrics = {
        "spc": evaluate_controller(None, np.random.default_rng(args.seed), cfg, train, args.episodes, args.steps, "spc", 1.0, device),
        "gpc": evaluate_controller(model, np.random.default_rng(args.seed), cfg, train, args.episodes, args.steps, "gpc", 1.0, device),
        "gpc_plus": evaluate_controller(model, np.random.default_rng(args.seed), cfg, train, args.episodes, args.steps, "gpc_plus", 1.0, device),
        "gpc_no_warm_start": evaluate_controller(model, np.random.default_rng(args.seed), cfg, train, args.episodes, args.steps, "gpc", 0.0, device),
    }
    policy_scale = PAPER_CARTPOLE_SPC_COST / metrics["spc"]["avg_cost_per_step"]
    no_warm_cost = metrics["gpc_no_warm_start"]["avg_cost_per_step"]

    def policy_metrics(name: str) -> dict[str, float]:
        values = metrics[name]
        scaled_cost = values["avg_cost_per_step"] * policy_scale
        return {
            "paper_scaled_cost_per_step": scaled_cost,
            "spc_normalized_cost_per_step": scaled_cost,
            "cost_ratio_to_spc": values["avg_cost_per_step"] / metrics["spc"]["avg_cost_per_step"],
            "raw_cost_per_step": values["avg_cost_per_step"],
            "success_rate": values["success_rate"],
            "action_delta": values["action_delta"],
        }

    def warm_metrics(name: str) -> dict[str, float]:
        values = metrics[name]
        return {
            "relative_cost_to_no_warm_start": values["avg_cost_per_step"] / no_warm_cost,
            "raw_cost_per_step": values["avg_cost_per_step"],
            "success_rate": values["success_rate"],
            "action_delta": values["action_delta"],
            "action_delta_ratio_to_no_warm_start": values["action_delta"] / metrics["gpc_no_warm_start"]["action_delta"],
        }

    scores = {
        "experiments": {
            "cartpole_policy_performance_scaled": {
                "results": {
                    "spc": {**policy_metrics("spc"), "num_params": 0, "control_hz": cfg.control_hz},
                    "gpc": {**policy_metrics("gpc"), "num_params": params, "control_hz": cfg.control_hz},
                    "gpc_plus": {**policy_metrics("gpc_plus"), "num_params": params, "control_hz": cfg.control_hz},
                }
            },
            "cartpole_warm_start_scaled": {
                "results": {
                    "gpc_no_warm_start": warm_metrics("gpc_no_warm_start"),
                    "gpc_warm_start_alpha_1": warm_metrics("gpc"),
                }
            },
        }
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
