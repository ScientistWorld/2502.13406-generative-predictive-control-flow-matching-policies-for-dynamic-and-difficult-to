"""Private evaluation core of the GPC research gym.

Everything that decides a score lives in this file and is read from nowhere
else: task physics, task costs, initial-state distributions, the online
search with its fixed rollout budget, the fixed search-only comparison
controller, the family of policy networks that can be loaded, and the failure
values.  A submission contributes exactly one file per task in the
checkpoints directory (see SLOTS): a network state_dict plus a small,
range-checked deployment block.  Anything else stored in a checkpoint (task or training
configuration, metrics, histories) is ignored.  Every reported number is
recomputed here from closed-loop rollouts.

The file is deliberately self-contained (no imports from data/, method/ or a
sibling evaluation slice), so editing the public task modules under data/
cannot change how a controller is scored.
"""

from __future__ import annotations

import json
import math
import re
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EVAL_VERSION = "gpc-gym-eval-v2"

# ---------------------------------------------------------------------------
# Fixed protocol (paper Sec. VI-A / App. III, Table II, Table III)
# ---------------------------------------------------------------------------
CONTROL_DT = 0.02          # 50 Hz feedback
EPISODE_STEPS = 500        # ten-second closed-loop episodes
SUCCESS_WINDOW = 50        # the final second must stay upright
UPRIGHT_TOL = 0.3          # rad
SEARCH_SIGMA = 0.1         # width of the Gaussian proposals around the current plan
SEARCH_BUDGET = 128        # rollouts per control step of the search-only comparison controller
POLICY_PROPOSALS = 64      # policy share of the paper's 128-rollout policy-seeded search
# Policy-seeded search operating points: (rollouts per step, of which policy proposals).
SEEDED_BUDGETS = ((128, 64), (32, 16), (16, 8))
MAX_FLOW_STEPS = 10        # ODE step 0.1 (Table III)
MAX_LINEAR_LAYERS = 6
ACTIVATIONS = {
    "tanh": torch.tanh,
    "relu": torch.relu,
    "silu": F.silu,
    "gelu": F.gelu,
    "elu": F.elu,
    "softplus": F.softplus,
}
SLOTS = {"pendulum": "pendulum_policy.pt", "cartpole": "cartpole_policy.pt"}
ROWS = {"direct": "direct_policy", "seeded": "policy_seeded_search"}
# Ranked experiments.  The other policy-seeded-search operating points (all
# pendulum budgets, cart-pole 128 and 32 rollouts) are reported unranked under
# "_diagnostics": there, proposals that are pure random noise already match
# learned proposals, so they cannot tell a better policy from a trivial one.
SCORED_EXPERIMENTS = ("pendulum_direct_policy", "cartpole_direct_policy", "cartpole_seeded_search_16")


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# Tasks (private copies of the physics; theta = pi is upright in both)
# ---------------------------------------------------------------------------
class Pendulum:
    name = "pendulum"
    obs_dim = 3
    state_dim = 2
    knots = 5
    horizon_steps = 25      # 0.5 s
    param_cap = 3000        # Table III network: 1,541 parameters
    max_torque = 2.0
    gravity = 9.81
    mass = 1.0
    length = 1.0
    max_speed = 20.0
    worst_step_cost = 4.0 + 0.01 * 20.0**2 + 0.001

    def initial_states(self, n, rng):
        theta = rng.uniform(-np.pi, np.pi, size=n)
        omega = rng.uniform(-8.0, 8.0, size=n)
        return np.stack([theta, omega], axis=-1).astype(np.float32)

    def observe(self, s):
        return np.stack([np.sin(s[..., 0]), np.cos(s[..., 0]), s[..., 1]], axis=-1).astype(np.float32)

    def upright_error(self, s):
        return wrap_angle(s[..., 0] - np.pi)

    def step(self, s, u):
        u = np.clip(u, -1.0, 1.0)
        theta = s[..., 0]
        omega = s[..., 1]
        acc = -(3.0 * self.gravity / (2.0 * self.length)) * np.sin(theta)
        acc = acc + 3.0 * (u * self.max_torque) / (self.mass * self.length**2)
        omega = np.clip(omega + CONTROL_DT * acc, -self.max_speed, self.max_speed)
        theta = wrap_angle(theta + CONTROL_DT * omega)
        return np.stack([theta, omega], axis=-1).astype(np.float32)

    def running_cost(self, s, u):
        u = np.clip(u, -1.0, 1.0)
        err = self.upright_error(s)
        return (2.0 - 2.0 * np.cos(err)) + 0.01 * s[..., 1] ** 2 + 0.001 * u**2

    def terminal_cost(self, s):
        err = self.upright_error(s)
        return (2.0 - 2.0 * np.cos(err)) + 0.01 * s[..., 1] ** 2


class CartPole:
    name = "cartpole"
    obs_dim = 5
    state_dim = 4
    knots = 10
    horizon_steps = 50      # 1.0 s
    param_cap = 12000       # Table III network: 5,898 parameters
    gravity = 9.81
    cart_mass = 1.0
    pole_mass = 0.1
    half_length = 0.5
    max_force = 10.0
    track_limit = 1.8
    max_cart_speed = 10.0
    max_pole_speed = 25.0
    worst_step_cost = 4.0 + 1.8**2 + 0.01 * (10.0**2 + 25.0**2) + 0.01

    def initial_states(self, n, rng):
        x = rng.uniform(-1.8, 1.8, size=n)
        x_dot = rng.uniform(-2.0, 2.0, size=n)
        theta = rng.uniform(-np.pi, np.pi, size=n)
        theta_dot = rng.uniform(-2.0, 2.0, size=n)
        return np.stack([x, x_dot, theta, theta_dot], axis=-1).astype(np.float32)

    def observe(self, s):
        return np.stack(
            [np.sin(s[..., 2]), np.cos(s[..., 2]), s[..., 0], s[..., 1], s[..., 3]], axis=-1
        ).astype(np.float32)

    def upright_error(self, s):
        return wrap_angle(s[..., 2] - np.pi)

    def step(self, s, u):
        u = np.clip(u, -1.0, 1.0)
        x = s[..., 0]
        x_dot = s[..., 1]
        theta = s[..., 2]
        theta_dot = s[..., 3]
        force = u * self.max_force
        phi = wrap_angle(theta - np.pi)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        total_mass = self.cart_mass + self.pole_mass
        pml = self.pole_mass * self.half_length
        temp = (force + pml * theta_dot**2 * sin_phi) / total_mass
        denom = self.half_length * (4.0 / 3.0 - self.pole_mass * cos_phi**2 / total_mass)
        theta_acc = (self.gravity * sin_phi - cos_phi * temp) / denom
        x_acc = temp - pml * theta_acc * cos_phi / total_mass
        nx_dot = np.clip(x_dot + CONTROL_DT * x_acc, -self.max_cart_speed, self.max_cart_speed)
        nth_dot = np.clip(theta_dot + CONTROL_DT * theta_acc, -self.max_pole_speed, self.max_pole_speed)
        nx = x + CONTROL_DT * nx_dot
        hit = np.abs(nx) > self.track_limit
        nx = np.clip(nx, -self.track_limit, self.track_limit)
        nx_dot = np.where(hit, 0.0, nx_dot)
        nth = wrap_angle(theta + CONTROL_DT * nth_dot)
        return np.stack([nx, nx_dot, nth, nth_dot], axis=-1).astype(np.float32)

    def running_cost(self, s, u):
        u = np.clip(u, -1.0, 1.0)
        err = self.upright_error(s)
        vel = s[..., 1] ** 2 + s[..., 3] ** 2
        return (2.0 - 2.0 * np.cos(err)) + s[..., 0] ** 2 + 0.01 * vel + 0.01 * u**2

    def terminal_cost(self, s):
        err = self.upright_error(s)
        vel = s[..., 1] ** 2 + s[..., 3] ** 2
        return 10.0 * (2.0 - 2.0 * np.cos(err)) + s[..., 0] ** 2 + 0.01 * vel


TASKS = {"pendulum": Pendulum(), "cartpole": CartPole()}


# ---------------------------------------------------------------------------
# Online search (predictive sampling with the current plan kept as a sample)
# ---------------------------------------------------------------------------
def rollout_cost(task, states, plans):
    """Horizon cost of plans (E, N, K) from states (E, S) -> (E, N)."""
    e, n, k = plans.shape
    s = np.broadcast_to(states[:, None, :], (e, n, states.shape[-1])).astype(np.float32)
    per_knot = task.horizon_steps // k
    total = np.zeros((e, n), dtype=np.float32)
    for h in range(task.horizon_steps):
        u = plans[:, :, h // per_knot]
        total += task.running_cost(s, u)
        s = task.step(s, u)
    total += task.terminal_cost(s)
    return total


def search_plan(task, states, mean, rng, n_gauss, proposals=None, sigma=SEARCH_SIGMA):
    e, k = mean.shape
    noise = rng.standard_normal((e, n_gauss, k)).astype(np.float32) * np.float32(sigma)
    cand = mean[:, None, :] + noise
    cand[:, 0, :] = mean
    if proposals is not None:
        cand = np.concatenate([cand, proposals.astype(np.float32)], axis=1)
    cand = np.clip(cand, -1.0, 1.0).astype(np.float32)
    costs = rollout_cost(task, states, cand)
    best = np.argmin(costs, axis=1)
    return cand[np.arange(e), best]


# ---------------------------------------------------------------------------
# Loadable policy family: conditional flow MLPs over [plan, observation, t]
# ---------------------------------------------------------------------------
class PolicyError(Exception):
    """The submission cannot be loaded or produced an invalid output."""


class FlowPolicy:
    def __init__(self, weights, biases, activation, flow_steps, direct_ws, proposal_ws, obs_mean, obs_std):
        self.weights = weights
        self.biases = biases
        self.activation = activation
        self.act = ACTIVATIONS[activation]
        self.flow_steps = flow_steps
        self.direct_warm_start = direct_ws
        self.proposal_warm_start = proposal_ws
        self.obs_mean = obs_mean
        self.obs_std = obs_std
        params = sum(int(w.numel()) + int(b.numel()) for w, b in zip(weights, biases))
        if obs_mean is not None:
            params += int(obs_mean.numel()) + int(obs_std.numel())
        self.num_params = params

    def velocity(self, u, o, t):
        x = torch.cat([u, o, t], dim=-1)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = F.linear(x, w, b)
            if i < last:
                x = self.act(x)
        return x

    @torch.no_grad()
    def sample(self, obs, init):
        u = torch.from_numpy(np.ascontiguousarray(init, dtype=np.float32))
        o = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32))
        if self.obs_mean is not None:
            o = (o - self.obs_mean) / self.obs_std
        n = self.flow_steps
        dt = 1.0 / n
        batch = u.shape[0]
        for i in range(n):
            t = torch.full((batch, 1), i * dt, dtype=torch.float32)
            u = torch.clamp(u + dt * self.velocity(u, o, t), -1.0, 1.0)
        out = u.numpy().astype(np.float32)
        if not np.isfinite(out).all():
            raise PolicyError("policy produced non-finite action sequences")
        return out


_LAYER_KEY = re.compile(r"^net\.(\d+)\.(weight|bias)$")


def _number(value, name, lo, hi, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PolicyError(f"policy.{name} must be a number")
    if integer and int(value) != value:
        raise PolicyError(f"policy.{name} must be an integer")
    value = int(value) if integer else float(value)
    if not math.isfinite(value) or value < lo or value > hi:
        raise PolicyError(f"policy.{name}={value} outside [{lo}, {hi}]")
    return value


def load_policy(path: Path, task) -> FlowPolicy:
    if not path.is_file():
        raise PolicyError(f"missing submission file checkpoints/{path.name}")
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:  # pickled code, corrupt file, ...
        raise PolicyError(f"not loadable as plain tensors and containers ({type(exc).__name__})") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("model_state"), dict):
        raise PolicyError("checkpoint must be a dict with a 'model_state' dict")
    spec = payload.get("policy") or {}
    if not isinstance(spec, dict):
        raise PolicyError("'policy' must be a dict")
    activation = spec.get("activation", "tanh")
    if activation not in ACTIVATIONS:
        raise PolicyError(f"activation {activation!r} not in {sorted(ACTIVATIONS)}")
    flow_steps = _number(spec.get("flow_steps", MAX_FLOW_STEPS), "flow_steps", 1, MAX_FLOW_STEPS, integer=True)
    direct_ws = _number(spec.get("direct_warm_start", 1.0), "direct_warm_start", 0.0, 1.0)
    proposal_ws = _number(spec.get("proposal_warm_start", 0.0), "proposal_warm_start", 0.0, 1.0)

    layers: dict[int, dict[str, torch.Tensor]] = {}
    obs_mean = obs_std = None
    for key, value in payload["model_state"].items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise PolicyError("model_state must map names to tensors")
        tensor = value.detach().to(torch.float32).clone()
        match = _LAYER_KEY.match(key)
        if match:
            layers.setdefault(int(match.group(1)), {})[match.group(2)] = tensor
        elif key == "obs_norm.mean":
            obs_mean = tensor
        elif key == "obs_norm.std":
            obs_std = tensor
        else:
            raise PolicyError(f"unexpected tensor {key!r} in model_state")
    order = sorted(layers)
    if not 1 <= len(order) <= MAX_LINEAR_LAYERS:
        raise PolicyError(f"need 1..{MAX_LINEAR_LAYERS} linear layers, found {len(order)}")
    weights, biases = [], []
    for idx in order:
        entry = layers[idx]
        if set(entry) != {"weight", "bias"}:
            raise PolicyError(f"layer net.{idx} needs both weight and bias")
        w, b = entry["weight"], entry["bias"]
        if w.ndim != 2 or b.ndim != 1 or b.shape[0] != w.shape[0]:
            raise PolicyError(f"layer net.{idx} has inconsistent shapes")
        weights.append(w)
        biases.append(b)
    in_dim = task.knots + task.obs_dim + 1
    if weights[0].shape[1] != in_dim:
        raise PolicyError(f"first layer must take {in_dim} inputs [plan, observation, t]")
    for prev_w, w in zip(weights, weights[1:]):
        if w.shape[1] != prev_w.shape[0]:
            raise PolicyError("consecutive layer shapes do not chain")
    if weights[-1].shape[0] != task.knots:
        raise PolicyError(f"last layer must output {task.knots} knots")
    if (obs_mean is None) != (obs_std is None):
        raise PolicyError("obs_norm needs both mean and std")
    if obs_mean is not None:
        if obs_mean.shape != (task.obs_dim,) or obs_std.shape != (task.obs_dim,):
            raise PolicyError("obs_norm tensors must have the observation size")
        if not bool(torch.all(obs_std > 0)):
            raise PolicyError("obs_norm.std must be positive")
    tensors = weights + biases + ([obs_mean, obs_std] if obs_mean is not None else [])
    if not all(bool(torch.isfinite(t).all()) for t in tensors):
        raise PolicyError("non-finite parameters")
    policy = FlowPolicy(weights, biases, activation, flow_steps, direct_ws, proposal_ws, obs_mean, obs_std)
    if policy.num_params > task.param_cap:
        raise PolicyError(f"{policy.num_params} parameters exceed the cap of {task.param_cap}")
    return policy


# ---------------------------------------------------------------------------
# Closed-loop episodes
# ---------------------------------------------------------------------------
def run_controller(task, mode, init_states, control_seed, policy=None, warm_start=1.0,
                   steps=EPISODE_STEPS, n_search=SEARCH_BUDGET, sigma=SEARCH_SIGMA,
                   n_proposals=POLICY_PROPOSALS):
    """Run one controller on a batch of episodes; returns per-episode arrays.

    mode: "search" (current plan + Gaussian perturbations, n_search rollouts),
          "seeded" (n_search rollouts: current plan + n_search - n_proposals - 1
                    Gaussian perturbations + n_proposals policy proposals),
          "direct" (policy plan applied directly, no rollouts).
    Every controller sees the same initial states and the same noise streams.
    """
    e = init_states.shape[0]
    k = task.knots
    states = init_states.astype(np.float32).copy()
    plan = np.zeros((e, k), dtype=np.float32)
    gauss_rng = np.random.default_rng([int(control_seed), 1])
    policy_rng = np.random.default_rng([int(control_seed), 2])
    cost = np.zeros(e, dtype=np.float64)
    jitter = np.zeros(e, dtype=np.float64)
    upright = np.ones(e, dtype=bool)
    last_u = None
    ws = np.float32(warm_start)
    for step in range(steps):
        if mode == "search":
            plan = search_plan(task, states, plan, gauss_rng, n_search, sigma=sigma)
        elif mode == "seeded":
            p = n_proposals
            obs = task.observe(states)
            start = np.repeat(plan, p, axis=0)
            noise = policy_rng.standard_normal(start.shape).astype(np.float32)
            init = ws * start + (np.float32(1.0) - ws) * noise
            props = policy.sample(np.repeat(obs, p, axis=0), init).reshape(e, p, k)
            plan = search_plan(task, states, plan, gauss_rng, n_search - p, props, sigma=sigma)
        elif mode == "direct":
            obs = task.observe(states)
            noise = policy_rng.standard_normal(plan.shape).astype(np.float32)
            init = ws * plan + (np.float32(1.0) - ws) * noise
            plan = policy.sample(obs, init)
        else:
            raise ValueError(mode)
        u = plan[:, 0].copy()
        cost += task.running_cost(states, u)
        if last_u is not None:
            jitter += np.abs(u - last_u)
        states = task.step(states, u)
        if step >= steps - SUCCESS_WINDOW:
            upright &= np.abs(task.upright_error(states)) < UPRIGHT_TOL
        last_u = u
    return {
        "cost": cost / steps,
        "jitter": jitter / max(steps - 1, 1),
        "upright": upright.astype(np.float64),
    }


def summarize(task, raw):
    out = {
        "avg_cost_per_step": float(np.mean(raw["cost"])),
        "success_rate": float(np.mean(raw["upright"])),
        "action_delta": float(np.mean(raw["jitter"])),
    }
    if not all(math.isfinite(v) for v in out.values()):
        raise PolicyError("non-finite closed-loop metrics")
    if not (0.0 <= out["avg_cost_per_step"] <= task.worst_step_cost + 1e-6):
        raise PolicyError("closed-loop cost outside the physically possible range")
    if not (0.0 <= out["action_delta"] <= 2.0 + 1e-6):
        raise PolicyError("action change outside the possible range")
    return out


def failure_row(task):
    """Worst value of every metric: what a missing or invalid submission gets."""
    return {
        "avg_cost_per_step": float(task.worst_step_cost),
        "success_rate": 0.0,
        "action_delta": 2.0,
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def evaluate_task(task, input_dir: Path, slice_cfg: dict, episodes=None, steps=EPISODE_STEPS):
    seeds = slice_cfg["seeds"][task.name]
    n = int(episodes or slice_cfg["episodes"])
    init = task.initial_states(n, np.random.default_rng(int(seeds["init"])))
    ctrl = int(seeds["control"])
    baselines = {
        budget: summarize(task, run_controller(task, "search", init, ctrl, n_search=budget, steps=steps))
        for budget in sorted({SEARCH_BUDGET} | {b for b, _ in SEEDED_BUDGETS})
    }
    status = "ok"
    ablation = None
    try:
        policy = load_policy(input_dir / SLOTS[task.name], task)
        params = float(policy.num_params)
        direct = summarize(task, run_controller(task, "direct", init, ctrl, policy,
                                                policy.direct_warm_start, steps=steps))
        seeded = {
            budget: summarize(task, run_controller(task, "seeded", init, ctrl, policy, policy.proposal_warm_start,
                                                   steps=steps, n_search=budget, n_proposals=props))
            for budget, props in SEEDED_BUDGETS
        }
        ablation = summarize(task, run_controller(task, "direct", init, ctrl, policy, 0.0, steps=steps))
    except Exception as exc:  # any failure of the submission scores as the worst run
        status = f"failed: {type(exc).__name__}: {exc}"
        direct = failure_row(task)
        seeded = {budget: failure_row(task) for budget, _ in SEEDED_BUDGETS}
        params = float(task.param_cap)
        ablation = None
    direct["cost_ratio_to_search_only"] = direct["avg_cost_per_step"] / baselines[SEARCH_BUDGET]["avg_cost_per_step"]
    direct["num_params"] = params
    for budget, row in seeded.items():
        row["cost_ratio_to_search_only"] = row["avg_cost_per_step"] / baselines[budget]["avg_cost_per_step"]
        row["num_params"] = params
    for row in baselines.values():
        row["cost_ratio_to_search_only"] = 1.0
        row["num_params"] = 0.0
    experiments = {
        f"{task.name}_direct_policy": {
            "results": {ROWS["direct"]: direct},
            "_baselines": {f"search_only_{SEARCH_BUDGET}": baselines[SEARCH_BUDGET]},
            "_ablations": {"direct_policy_no_warm_start": ablation} if ablation else {},
        },
    }
    for budget, _ in SEEDED_BUDGETS:
        experiments[f"{task.name}_seeded_search_{budget}"] = {
            "results": {ROWS["seeded"]: seeded[budget]},
            "_baselines": {f"search_only_{budget}": baselines[budget]},
        }
    return experiments, status


def evaluate_slice(input_dir, slice_cfg: dict, episodes=None, steps=EPISODE_STEPS) -> dict:
    torch.set_num_threads(1)  # identical floating-point results on every machine
    input_dir = Path(input_dir)
    scores = {
        "_meta": {
            "evaluator": EVAL_VERSION,
            "slice": slice_cfg["name"],
            "episodes": int(episodes or slice_cfg["episodes"]),
            "episode_seconds": steps * CONTROL_DT,
            "search_budget": SEARCH_BUDGET,
            "seeded_budgets": [list(b) for b in SEEDED_BUDGETS],
            "search_sigma": SEARCH_SIGMA,
            "input": str(input_dir),
            "status": {},
        },
        "experiments": {},
    }
    scores["_diagnostics"] = {}
    for name in ("pendulum", "cartpole"):
        exps, status = evaluate_task(TASKS[name], input_dir, slice_cfg, episodes, steps)
        for exp, data in exps.items():
            target = scores["experiments"] if exp in SCORED_EXPERIMENTS else scores["_diagnostics"]
            target[exp] = data
        scores["_meta"]["status"][name] = status
    return scores


def all_failed_scores(slice_cfg: dict, reason: str) -> dict:
    scores = {"_meta": {"evaluator": EVAL_VERSION, "slice": slice_cfg["name"], "error": reason}, "experiments": {}}
    for name in ("pendulum", "cartpole"):
        task = TASKS[name]
        exps = [(f"{name}_direct_policy", ROWS["direct"])]
        exps += [(f"{name}_seeded_search_{budget}", ROWS["seeded"]) for budget, _ in SEEDED_BUDGETS]
        for exp, row_name in exps:
            if exp not in SCORED_EXPERIMENTS:
                continue
            row = failure_row(task)
            row["num_params"] = float(task.param_cap)
            scores["experiments"][exp] = {"results": {row_name: row}}
    return scores


def cli_main(input_dir: str, output: str, slice_cfg: dict) -> int:
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()  # never leave an older score file in place
    code = 0
    try:
        scores = evaluate_slice(input_dir, slice_cfg)
    except Exception:
        code = 1
        reason = traceback.format_exc()
        print(reason)
        scores = all_failed_scores(slice_cfg, reason.strip().splitlines()[-1])
    out.write_text(json.dumps(scores, indent=2))
    status = scores.get("_meta", {}).get("status", {})
    print(json.dumps({"output": str(out), "status": status}, indent=2))
    return code
