"""Generative Predictive Control reproduction on cart-pole balancing."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.cartpole_task import (  # noqa: E402
    CartPoleConfig,
    dynamics_step,
    observe,
    rollout_cost,
    sample_initial_states,
)


def load_torch_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


@dataclass
class TrainConfig:
    seed: int = 11
    iterations: int = 10
    envs: int = 128
    episode_steps: int = 100
    spc_samples: int = 8
    policy_samples: int = 2
    sigma: float = 0.75
    epochs: int = 100
    batch_size: int = 128
    lr: float = 1e-3
    hidden: int = 64
    flow_steps: int = 10
    gamma: float = 2.0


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


def collect_iteration(
    model: FlowMLP | None,
    rng: np.random.Generator,
    cfg: CartPoleConfig,
    tc: TrainConfig,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    states = sample_initial_states(tc.envs, rng)
    prev = np.clip(rng.normal(0.0, tc.sigma, size=(tc.envs, cfg.knots)), -1.0, 1.0).astype(np.float32)
    obs_rows, prev_rows, target_rows, costs = [], [], [], []
    for _ in range(tc.episode_steps):
        obs = observe(states)
        policy = None
        if model is not None and tc.policy_samples > 0:
            tiled_obs = np.repeat(obs, tc.policy_samples, axis=0)
            init = np.repeat(prev, tc.policy_samples, axis=0)
            init = 0.5 * init + 0.5 * rng.normal(size=init.shape).astype(np.float32)
            policy = integrate_flow(model, tiled_obs, init, tc.flow_steps, device)
            policy = policy.reshape(tc.envs, tc.policy_samples, cfg.knots)
        target = predictive_sampling(states, prev, rng, cfg, tc.sigma, tc.spc_samples, policy)
        obs_rows.append(obs)
        prev_rows.append(prev.copy())
        target_rows.append(target.copy())
        costs.append(float(np.mean(rollout_cost(states, target, cfg)) / cfg.horizon_steps))
        states = dynamics_step(states, target[:, 0], cfg)
        prev = np.concatenate([target[:, 1:], target[:, -1:]], axis=1)
    return (
        np.concatenate(obs_rows).astype(np.float32),
        np.concatenate(prev_rows).astype(np.float32),
        np.concatenate(target_rows).astype(np.float32),
        float(np.mean(costs)),
    )


def train_flow(
    model: FlowMLP,
    obs: np.ndarray,
    prev: np.ndarray,
    target: np.ndarray,
    tc: TrainConfig,
    device: torch.device,
) -> float:
    ds = TensorDataset(
        torch.as_tensor(obs, dtype=torch.float32),
        torch.as_tensor(prev, dtype=torch.float32),
        torch.as_tensor(target, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=tc.batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=tc.lr)
    model.train()
    last = math.nan
    for _ in range(tc.epochs):
        losses = []
        for obs_b, prev_b, target_b in loader:
            obs_b, prev_b, target_b = obs_b.to(device), prev_b.to(device), target_b.to(device)
            u0 = torch.randn_like(target_b)
            t = torch.rand((target_b.shape[0], 1), device=device)
            u_t = t * target_b + (1.0 - t) * u0
            desired = target_b - u0
            pred = model(u_t, obs_b, t)
            update = target_b - prev_b
            flow_dir = target_b - u0
            cos = nn.functional.cosine_similarity(update, flow_dir, dim=-1, eps=1e-6)
            weight = torch.exp(-tc.gamma * (1.0 - cos)).detach()
            loss = (weight * torch.mean((pred - desired) ** 2, dim=-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        last = float(np.mean(losses))
    return last


def evaluate_policy(
    model: FlowMLP | None,
    rng: np.random.Generator,
    cfg: CartPoleConfig,
    tc: TrainConfig,
    episodes: int,
    steps: int,
    mode: str,
    warm_start_alpha: float = 1.0,
    device: torch.device | None = None,
) -> dict[str, float]:
    states = sample_initial_states(episodes, rng)
    prev = np.zeros((episodes, cfg.knots), dtype=np.float32)
    total_cost = 0.0
    smooth_terms = []
    last_action = np.zeros(episodes, dtype=np.float32)
    for k in range(steps):
        obs = observe(states)
        if mode == "spc":
            target = predictive_sampling(states, prev, rng, cfg, tc.sigma, 128)
        elif mode == "gpc":
            assert model is not None and device is not None
            init = warm_start_alpha * prev + (1.0 - warm_start_alpha) * rng.normal(size=prev.shape)
            target = integrate_flow(model, obs, init.astype(np.float32), tc.flow_steps, device)
        elif mode == "gpc_plus":
            assert model is not None and device is not None
            tiled_obs = np.repeat(obs, 64, axis=0)
            init = np.repeat(prev, 64, axis=0)
            init = warm_start_alpha * init + (1.0 - warm_start_alpha) * rng.normal(size=init.shape)
            policy = integrate_flow(model, tiled_obs, init.astype(np.float32), tc.flow_steps, device)
            policy = policy.reshape(episodes, 64, cfg.knots)
            target = predictive_sampling(states, prev, rng, cfg, tc.sigma, 64, policy)
        else:
            raise ValueError(mode)
        action = target[:, 0]
        total_cost += float(np.sum(rollout_cost(states, target[:, : cfg.knots], cfg) / cfg.horizon_steps))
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="checkpoints/gpc_cartpole.pt")
    parser.add_argument("--metrics", default="checkpoints/gpc_cartpole_metrics.json")
    parser.add_argument("--resume-state", default="checkpoints/gpc_cartpole_resume.pt")
    parser.add_argument("--resume", action="store_true", help="Resume from --resume-state if it exists.")
    parser.add_argument("--iterations", type=int, default=TrainConfig.iterations)
    parser.add_argument("--envs", type=int, default=TrainConfig.envs)
    parser.add_argument("--episode-steps", type=int, default=TrainConfig.episode_steps)
    parser.add_argument("--spc-samples", type=int, default=TrainConfig.spc_samples)
    parser.add_argument("--policy-samples", type=int, default=TrainConfig.policy_samples)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument(
        "--skip-internal-eval",
        action="store_true",
        help="Write checkpoint and history only; use eval/evaluate_cartpole.py for scoring.",
    )
    args = parser.parse_args()

    tc = TrainConfig(
        iterations=args.iterations,
        envs=args.envs,
        episode_steps=args.episode_steps,
        spc_samples=args.spc_samples,
        policy_samples=args.policy_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    cfg = CartPoleConfig()
    rng = np.random.default_rng(tc.seed)
    torch.manual_seed(tc.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FlowMLP(obs_dim=5, action_dim=cfg.knots, hidden=tc.hidden).to(device)

    obs_all, prev_all, target_all = [], [], []
    history = []
    resume_path = Path(args.resume_state)
    if args.resume and resume_path.exists():
        state = load_torch_checkpoint(resume_path, device)
        saved_tc = state.get("train_config")
        saved_cfg = state.get("task_config")
        if saved_tc != asdict(tc) or saved_cfg != asdict(cfg):
            raise ValueError(f"Resume state {resume_path} does not match the requested cart-pole configuration")
        model.load_state_dict(state["model_state"])
        obs_all = state["obs_all"]
        prev_all = state["prev_all"]
        target_all = state["target_all"]
        history = state["history"]
        rng.bit_generator.state = state["rng_state"]
        if "torch_rng_state" in state:
            torch.random.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state_all" in state:
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
        print(json.dumps({"resumed_iterations": len(history), "resume_state": str(resume_path)}), flush=True)

    def write_training_state() -> None:
        payload = {
            "model_state": model.state_dict(),
            "train_config": asdict(tc),
            "task_config": asdict(cfg),
            "history": history,
            "obs_all": obs_all,
            "prev_all": prev_all,
            "target_all": target_all,
            "rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.random.get_rng_state(),
        }
        if device.type == "cuda":
            payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, resume_path)

    for it in range(len(history), tc.iterations):
        obs, prev, target, spc_cost = collect_iteration(model if it > 0 else None, rng, cfg, tc, device)
        obs_all.append(obs)
        prev_all.append(prev)
        target_all.append(target)
        loss = train_flow(model, np.concatenate(obs_all), np.concatenate(prev_all), np.concatenate(target_all), tc, device)
        history.append({"iteration": it + 1, "spc_target_cost": spc_cost, "flow_loss": loss})
        print(json.dumps(history[-1]), flush=True)
        write_training_state()

    ckpt = {
        "model_state": model.state_dict(),
        "train_config": asdict(tc),
        "task_config": asdict(cfg),
        "history": history,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.output)

    metrics_payload: dict[str, object] = {"history": history}
    if not args.skip_internal_eval:
        eval_seed = tc.seed + 1000
        metrics_payload["metrics"] = {
            "gpc": evaluate_policy(model, np.random.default_rng(eval_seed), cfg, tc, 32, 100, "gpc", 1.0, device),
            "gpc_no_warm_start": evaluate_policy(
                model, np.random.default_rng(eval_seed), cfg, tc, 32, 100, "gpc", 0.0, device
            ),
            "gpc_plus": evaluate_policy(model, np.random.default_rng(eval_seed), cfg, tc, 16, 100, "gpc_plus", 1.0, device),
            "spc": evaluate_policy(None, np.random.default_rng(eval_seed), cfg, tc, 16, 100, "spc"),
        }
    Path(args.metrics).write_text(json.dumps(metrics_payload, indent=2))


if __name__ == "__main__":
    main()
