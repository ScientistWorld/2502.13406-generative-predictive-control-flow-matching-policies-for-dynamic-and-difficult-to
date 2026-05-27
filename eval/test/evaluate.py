"""Held-out test-slice evaluator for the GPC research gym.

This wrapper is method-agnostic and intentionally independent from
eval/train/. It uses held-out RNG seeds, writes scoring/scores_test.json, and
checks against scores_train.json when available so test reports the same method
entries the visible train slice scored.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_INPUT = "checkpoints"
SLICE_NAME = "test"
PENDULUM_SEED = 2026201
CARTPOLE_SEED = 2026203


def load_eval_module(name: str, relative_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {relative_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pendulum_eval = load_eval_module("test_pendulum_eval", "eval/evaluate_pendulum.py")
cartpole_eval = load_eval_module("test_cartpole_eval", "eval/evaluate_cartpole.py")


def slug_for_checkpoint(task: str, checkpoint: Path, task_count: int) -> str:
    """Return a stable result-key prefix for multi-checkpoint comparisons."""
    canonical = f"gpc_{task}"
    stem = checkpoint.stem
    if task_count == 1 and stem == canonical:
        return ""
    stem = re.sub(r"_checkpoint$|_ckpt$", "", stem)
    stem = re.sub(rf"^{re.escape(canonical)}_?", "", stem)
    stem = re.sub(rf"^{re.escape(task)}_?", "", stem)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").lower()
    if not slug:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", checkpoint.stem).strip("_").lower()
    return f"{task}_{slug}__"


def discover_checkpoints(input_path: Path) -> dict[str, list[Path]]:
    paths: list[Path]
    if input_path.is_file():
        paths = [input_path]
    elif input_path.is_dir():
        paths = sorted(
            p
            for p in input_path.rglob("*.pt")
            if "resume" not in p.stem.lower() and not p.name.startswith(".")
        )
    else:
        raise FileNotFoundError(f"Missing checkpoint file or directory: {input_path}")

    grouped = {"pendulum": [], "cartpole": []}
    for path in paths:
        name = path.name.lower()
        if "pendulum" in name:
            grouped["pendulum"].append(path)
        elif "cartpole" in name or "cart_pole" in name:
            grouped["cartpole"].append(path)
    if not grouped["pendulum"] and not grouped["cartpole"]:
        raise FileNotFoundError(f"No pendulum/cartpole .pt checkpoints found under {input_path}")
    return grouped


def put_result(scores: dict, experiment: str, method: str, metrics: dict[str, float]) -> None:
    exp = scores.setdefault("experiments", {}).setdefault(experiment, {"results": {}})
    exp["results"][method] = metrics


def policy_metrics(values: dict[str, float], spc_cost: float) -> dict[str, float]:
    return {
        **values,
        "cost_ratio_to_spc": values["avg_cost_per_step"] / spc_cost,
    }


def warm_metrics(values: dict[str, float], no_warm_cost: float, no_warm_delta: float) -> dict[str, float]:
    return {
        **values,
        "relative_cost_to_no_warm_start": values["avg_cost_per_step"] / no_warm_cost,
        "action_delta_ratio_to_no_warm_start": values["action_delta"] / max(no_warm_delta, 1e-12),
    }


def flow_validation_loss(
    model: torch.nn.Module,
    rng: np.random.Generator,
    cfg,
    train: dict,
    examples: int,
    device: torch.device,
) -> float:
    sigma = float(train.get("sigma", 0.75))
    gamma = float(train.get("gamma", 2.0))
    spc_samples = max(int(train.get("spc_samples", 8)), 32)
    states = pendulum_eval.sample_initial_states(examples, rng)
    prev = np.clip(rng.normal(0.0, sigma, size=(examples, cfg.knots)), -1.0, 1.0).astype(np.float32)
    obs = pendulum_eval.observe(states)
    target = pendulum_eval.predictive_sampling(states, prev, rng, cfg, sigma, spc_samples)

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
        cos = torch.nn.functional.cosine_similarity(update, flow_dir, dim=-1, eps=1e-6)
        weight = torch.exp(-gamma * (1.0 - cos))
        loss = (weight * torch.mean((pred - desired) ** 2, dim=-1)).mean()
    return float(loss.cpu())


def evaluate_pendulum_checkpoint(
    scores: dict,
    checkpoint: Path,
    prefix: str,
    episodes: int,
    steps: int,
    flow_examples: int,
    device: torch.device,
) -> None:
    payload = torch.load(checkpoint, map_location=device)
    cfg, train = pendulum_eval.load_cfg(payload)
    hidden = int(train.get("hidden", 32))
    model = pendulum_eval.FlowMLP(obs_dim=3, action_dim=cfg.knots, hidden=hidden).to(device)
    model.load_state_dict(payload["model_state"])
    params = pendulum_eval.count_params(model)

    metrics = {
        "spc": pendulum_eval.evaluate_controller(
            None, np.random.default_rng(PENDULUM_SEED), cfg, train, episodes, steps, "spc", 1.0, device
        ),
        "gpc": pendulum_eval.evaluate_controller(
            model, np.random.default_rng(PENDULUM_SEED), cfg, train, episodes, steps, "gpc", 1.0, device
        ),
        "gpc_plus": pendulum_eval.evaluate_controller(
            model, np.random.default_rng(PENDULUM_SEED), cfg, train, episodes, steps, "gpc_plus", 1.0, device
        ),
        "gpc_no_warm_start": pendulum_eval.evaluate_controller(
            model, np.random.default_rng(PENDULUM_SEED), cfg, train, episodes, steps, "gpc", 0.0, device
        ),
    }
    spc_cost = metrics["spc"]["avg_cost_per_step"]
    no_warm_cost = metrics["gpc_no_warm_start"]["avg_cost_per_step"]
    no_warm_delta = metrics["gpc_no_warm_start"]["action_delta"]

    put_result(
        scores,
        "pendulum_policy_performance_scaled",
        f"{prefix}spc",
        {**policy_metrics(metrics["spc"], spc_cost), "num_params": 0, "control_hz": cfg.control_hz},
    )
    put_result(
        scores,
        "pendulum_policy_performance_scaled",
        f"{prefix}gpc",
        {**policy_metrics(metrics["gpc"], spc_cost), "num_params": params, "control_hz": cfg.control_hz},
    )
    put_result(
        scores,
        "pendulum_policy_performance_scaled",
        f"{prefix}gpc_plus",
        {**policy_metrics(metrics["gpc_plus"], spc_cost), "num_params": params, "control_hz": cfg.control_hz},
    )
    put_result(
        scores,
        "pendulum_warm_start_scaled",
        f"{prefix}gpc_no_warm_start",
        warm_metrics(metrics["gpc_no_warm_start"], no_warm_cost, no_warm_delta),
    )
    put_result(
        scores,
        "pendulum_warm_start_scaled",
        f"{prefix}gpc_warm_start_alpha_1",
        warm_metrics(metrics["gpc"], no_warm_cost, no_warm_delta),
    )

    history = payload.get("history", [])
    if history:
        validation_loss = flow_validation_loss(
            model, np.random.default_rng(PENDULUM_SEED + 17), cfg, train, flow_examples, device
        )
        put_result(
            scores,
            "pendulum_training_stability_scaled",
            f"{prefix}gpc",
            {
                "first_iteration_target_cost": history[0]["spc_target_cost"],
                "last_iteration_target_cost": history[-1]["spc_target_cost"],
                "final_flow_loss": validation_loss,
                "heldout_final_flow_loss": validation_loss,
            },
        )


def evaluate_cartpole_checkpoint(
    scores: dict,
    checkpoint: Path,
    prefix: str,
    episodes: int,
    steps: int,
    device: torch.device,
) -> None:
    payload = torch.load(checkpoint, map_location=device)
    task = payload.get("task_config", {})
    train = payload.get("train_config", {})
    cfg = cartpole_eval.CartPoleConfig(
        **{k: v for k, v in task.items() if k in cartpole_eval.CartPoleConfig.__dataclass_fields__}
    )
    model = cartpole_eval.FlowMLP(obs_dim=5, action_dim=cfg.knots, hidden=int(train.get("hidden", 64))).to(device)
    model.load_state_dict(payload["model_state"])
    params = cartpole_eval.count_params(model)

    metrics = {
        "spc": cartpole_eval.evaluate_controller(
            None, np.random.default_rng(CARTPOLE_SEED), cfg, train, episodes, steps, "spc", 1.0, device
        ),
        "gpc": cartpole_eval.evaluate_controller(
            model, np.random.default_rng(CARTPOLE_SEED), cfg, train, episodes, steps, "gpc", 1.0, device
        ),
        "gpc_plus": cartpole_eval.evaluate_controller(
            model, np.random.default_rng(CARTPOLE_SEED), cfg, train, episodes, steps, "gpc_plus", 1.0, device
        ),
        "gpc_no_warm_start": cartpole_eval.evaluate_controller(
            model, np.random.default_rng(CARTPOLE_SEED), cfg, train, episodes, steps, "gpc", 0.0, device
        ),
    }
    policy_scale = cartpole_eval.PAPER_CARTPOLE_SPC_COST / metrics["spc"]["avg_cost_per_step"]
    no_warm_cost = metrics["gpc_no_warm_start"]["avg_cost_per_step"]

    def cartpole_policy_metrics(name: str) -> dict[str, float]:
        values = metrics[name]
        return {
            "spc_normalized_cost_per_step": values["avg_cost_per_step"] * policy_scale,
            "raw_cost_per_step": values["avg_cost_per_step"],
            "cost_ratio_to_spc": values["avg_cost_per_step"] / metrics["spc"]["avg_cost_per_step"],
            "success_rate": values["success_rate"],
            "action_delta": values["action_delta"],
        }

    def cartpole_warm_metrics(name: str) -> dict[str, float]:
        values = metrics[name]
        return {
            "relative_cost_to_no_warm_start": values["avg_cost_per_step"] / no_warm_cost,
            "raw_cost_per_step": values["avg_cost_per_step"],
            "success_rate": values["success_rate"],
            "action_delta": values["action_delta"],
            "action_delta_ratio_to_no_warm_start": values["action_delta"]
            / max(metrics["gpc_no_warm_start"]["action_delta"], 1e-12),
        }

    put_result(
        scores,
        "cartpole_policy_performance_scaled",
        f"{prefix}spc",
        {**cartpole_policy_metrics("spc"), "num_params": 0, "control_hz": cfg.control_hz},
    )
    put_result(
        scores,
        "cartpole_policy_performance_scaled",
        f"{prefix}gpc",
        {**cartpole_policy_metrics("gpc"), "num_params": params, "control_hz": cfg.control_hz},
    )
    put_result(
        scores,
        "cartpole_policy_performance_scaled",
        f"{prefix}gpc_plus",
        {**cartpole_policy_metrics("gpc_plus"), "num_params": params, "control_hz": cfg.control_hz},
    )
    put_result(
        scores,
        "cartpole_warm_start_scaled",
        f"{prefix}gpc_no_warm_start",
        cartpole_warm_metrics("gpc_no_warm_start"),
    )
    put_result(scores, "cartpole_warm_start_scaled", f"{prefix}gpc_warm_start_alpha_1", cartpole_warm_metrics("gpc"))


def result_key_sets(scores: dict) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for exp_name, exp_data in scores.get("experiments", {}).items():
        if exp_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", {})
        if isinstance(results, dict):
            out[exp_name] = {name for name in results if not name.startswith("_")}
    return out


def enforce_train_key_match(test_scores: dict, train_scores_path: Path) -> None:
    if not train_scores_path.exists():
        return
    train_scores = json.loads(train_scores_path.read_text())
    train_keys = result_key_sets(train_scores)
    test_keys = result_key_sets(test_scores)
    errors = []
    for exp_name, expected in train_keys.items():
        actual = test_keys.get(exp_name, set())
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing or extra:
            errors.append(f"{exp_name}: missing={missing}, extra={extra}")
    unexpected_exps = sorted(set(test_keys) - set(train_keys))
    if unexpected_exps:
        errors.append(f"unexpected experiments absent from train slice: {unexpected_exps}")
    if errors:
        joined = "\n  ".join(errors)
        raise ValueError(f"Test slice result keys do not match scoring/scores_train.json:\n  {joined}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "--checkpoint", dest="input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--pendulum-episodes", type=int, default=64)
    parser.add_argument("--pendulum-steps", type=int, default=200)
    parser.add_argument("--pendulum-flow-examples", type=int, default=512)
    parser.add_argument("--cartpole-episodes", type=int, default=64)
    parser.add_argument("--cartpole-steps", type=int, default=100)
    args = parser.parse_args()

    grouped = discover_checkpoints(Path(args.input))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores: dict = {
        "_meta": {
            "slice": SLICE_NAME,
            "split": "held-out fixed RNG seeds for initial states and controller sampling",
            "pendulum_seed": PENDULUM_SEED,
            "cartpole_seed": CARTPOLE_SEED,
            "input": str(args.input),
        },
        "experiments": {},
    }

    for checkpoint in grouped["pendulum"]:
        prefix = slug_for_checkpoint("pendulum", checkpoint, len(grouped["pendulum"]))
        evaluate_pendulum_checkpoint(
            scores,
            checkpoint,
            prefix,
            args.pendulum_episodes,
            args.pendulum_steps,
            args.pendulum_flow_examples,
            device,
        )
    for checkpoint in grouped["cartpole"]:
        prefix = slug_for_checkpoint("cartpole", checkpoint, len(grouped["cartpole"]))
        evaluate_cartpole_checkpoint(scores, checkpoint, prefix, args.cartpole_episodes, args.cartpole_steps, device)

    enforce_train_key_match(scores, Path(args.train_scores))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
