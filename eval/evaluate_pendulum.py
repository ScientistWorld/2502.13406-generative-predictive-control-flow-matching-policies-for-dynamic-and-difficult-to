"""Method-independent closed-loop evaluation for pendulum GPC artifacts.

The evaluator intentionally does not import from method/. It accepts a checkpoint
with a flow-network state dict and config metadata, reruns the pendulum rollouts,
and writes scoring/scores.json.
"""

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
DEFAULT_CHECKPOINT = "checkpoints/gpc_pendulum.pt"

from data.pendulum_task import (  # noqa: E402
    PendulumConfig,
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


def load_cfg(payload: dict) -> tuple[PendulumConfig, dict]:
    task = payload.get("task_config", {})
    train = payload.get("train_config", {})
    cfg = PendulumConfig(**{k: v for k, v in task.items() if k in PendulumConfig.__dataclass_fields__})
    return cfg, train


def integrate_flow(
    model: FlowMLP,
    obs: np.ndarray,
    initial_u: np.ndarray,
    steps: int,
    device: torch.device,
) -> np.ndarray:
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
    cfg: PendulumConfig,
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
    cfg: PendulumConfig,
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

    angle_err = np.abs(((states[:, 0] - math.pi + math.pi) % (2 * math.pi)) - math.pi)
    success = np.mean((angle_err < 0.45) & (np.abs(states[:, 1]) < 1.5))
    smooth = float(np.mean(np.concatenate(smooth_terms))) if smooth_terms else 0.0
    return {
        "avg_cost_per_step": total_cost / (episodes * steps),
        "success_rate": float(success),
        "action_delta": smooth,
    }


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def flow_validation_loss(
    model: FlowMLP,
    rng: np.random.Generator,
    cfg: PendulumConfig,
    train: dict,
    examples: int,
    device: torch.device,
) -> float:
    sigma = float(train.get("sigma", 0.75))
    gamma = float(train.get("gamma", 2.0))
    spc_samples = max(int(train.get("spc_samples", 8)), 32)
    states = sample_initial_states(examples, rng)
    prev = np.clip(rng.normal(0.0, sigma, size=(examples, cfg.knots)), -1.0, 1.0).astype(np.float32)
    obs = observe(states)
    target = predictive_sampling(states, prev, rng, cfg, sigma, spc_samples)

    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
    prev_t = torch.as_tensor(prev, dtype=torch.float32, device=device)
    target_t = torch.as_tensor(target, dtype=torch.float32, device=device)
    u0 = torch.as_tensor(rng.normal(size=target.shape), dtype=torch.float32, device=device)
    t = torch.as_tensor(rng.random((examples, 1)), dtype=torch.float32, device=device)
    u_t = t * target_t + (1.0 - t) * u0
    desired = target_t - u0
    update = target_t - prev_t
    flow_dir = target_t - u0

    model.eval()
    with torch.no_grad():
        pred = model(u_t, obs_t, t)
        cos = nn.functional.cosine_similarity(update, flow_dir, dim=-1, eps=1e-6)
        weight = torch.exp(-gamma * (1.0 - cos))
        loss = (weight * torch.mean((pred - desired) ** 2, dim=-1)).mean()
    return float(loss.cpu())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", "--input", dest="checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--flow-examples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1007)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(args.checkpoint) == DEFAULT_CHECKPOINT:
        payload = torch.load("checkpoints/gpc_pendulum.pt", map_location=device)
    else:
        payload = torch.load(ckpt_path, map_location=device)
    cfg, train = load_cfg(payload)
    hidden = int(train.get("hidden", 32))
    model = FlowMLP(obs_dim=3, action_dim=cfg.knots, hidden=hidden).to(device)
    model.load_state_dict(payload["model_state"])
    params = count_params(model)
    history = payload.get("history", [])

    eval_seed = int(args.seed)
    metrics = {
        "spc": evaluate_controller(None, np.random.default_rng(eval_seed), cfg, train, args.episodes, args.steps, "spc", 1.0, device),
        "gpc": evaluate_controller(model, np.random.default_rng(eval_seed), cfg, train, args.episodes, args.steps, "gpc", 1.0, device),
        "gpc_plus": evaluate_controller(model, np.random.default_rng(eval_seed), cfg, train, args.episodes, args.steps, "gpc_plus", 1.0, device),
        "gpc_no_warm_start": evaluate_controller(model, np.random.default_rng(eval_seed), cfg, train, args.episodes, args.steps, "gpc", 0.0, device),
    }
    spc_cost = metrics["spc"]["avg_cost_per_step"]
    no_warm_cost = metrics["gpc_no_warm_start"]["avg_cost_per_step"]
    no_warm_delta = metrics["gpc_no_warm_start"]["action_delta"]

    def policy_metrics(name: str) -> dict[str, float]:
        values = metrics[name]
        return {
            **values,
            "cost_ratio_to_spc": values["avg_cost_per_step"] / spc_cost,
        }

    def warm_metrics(name: str) -> dict[str, float]:
        values = metrics[name]
        return {
            **values,
            "relative_cost_to_no_warm_start": values["avg_cost_per_step"] / no_warm_cost,
            "action_delta_ratio_to_no_warm_start": values["action_delta"] / no_warm_delta,
        }

    scores = {
        "experiments": {
            "pendulum_policy_performance_scaled": {
                "results": {
                    "spc": {**policy_metrics("spc"), "num_params": 0, "control_hz": cfg.control_hz},
                    "gpc": {**policy_metrics("gpc"), "num_params": params, "control_hz": cfg.control_hz},
                    "gpc_plus": {**policy_metrics("gpc_plus"), "num_params": params, "control_hz": cfg.control_hz},
                }
            },
            "pendulum_warm_start_scaled": {
                "results": {
                    "gpc_no_warm_start": warm_metrics("gpc_no_warm_start"),
                    "gpc_warm_start_alpha_1": warm_metrics("gpc"),
                }
            },
        }
    }
    if history:
        heldout_loss = flow_validation_loss(
            model, np.random.default_rng(eval_seed + 17), cfg, train, args.flow_examples, device
        )
        scores["experiments"]["pendulum_training_stability_scaled"] = {
            "results": {
                "gpc": {
                    "first_iteration_target_cost": history[0]["spc_target_cost"],
                    "last_iteration_target_cost": history[-1]["spc_target_cost"],
                    "final_flow_loss": history[-1]["flow_loss"],
                    "heldout_final_flow_loss": heldout_loss,
                }
            }
        }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
