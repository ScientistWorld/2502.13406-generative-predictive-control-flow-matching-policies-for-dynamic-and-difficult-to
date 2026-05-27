"""Pendulum swing-up task used for the GPC reproduction.

The task mirrors the smallest example in the paper: torque-limited pendulum
swing-up at 50 Hz, with observations [sin(theta), cos(theta), theta_dot] and
a 0.5 s receding planning horizon represented by 5 zero-order-hold knots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PendulumConfig:
    dt: float = 0.02
    max_torque: float = 2.0
    max_speed: float = 8.0
    gravity: float = 9.81
    mass: float = 1.0
    length: float = 1.0
    horizon_seconds: float = 0.5
    knots: int = 5
    control_hz: int = 50

    @property
    def horizon_steps(self) -> int:
        return int(round(self.horizon_seconds / self.dt))

    @property
    def steps_per_knot(self) -> int:
        return self.horizon_steps // self.knots


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def observe(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float32)
    theta = states[..., 0]
    omega = states[..., 1]
    return np.stack([np.sin(theta), np.cos(theta), omega], axis=-1).astype(np.float32)


def sample_initial_states(n: int, rng: np.random.Generator) -> np.ndarray:
    theta = rng.uniform(-0.35, 0.35, size=n).astype(np.float32)
    omega = rng.uniform(-0.5, 0.5, size=n).astype(np.float32)
    return np.stack([theta, omega], axis=-1)


def expand_knots(action_knots: np.ndarray, cfg: PendulumConfig) -> np.ndarray:
    """Convert (..., knots) normalized actions to (..., horizon_steps)."""
    repeated = np.repeat(action_knots, cfg.steps_per_knot, axis=-1)
    if repeated.shape[-1] < cfg.horizon_steps:
        pad = cfg.horizon_steps - repeated.shape[-1]
        repeated = np.concatenate([repeated, np.repeat(repeated[..., -1:], pad, axis=-1)], axis=-1)
    return repeated[..., : cfg.horizon_steps]


def dynamics_step(states: np.ndarray, normalized_u: np.ndarray, cfg: PendulumConfig) -> np.ndarray:
    theta = states[..., 0]
    omega = states[..., 1]
    torque = np.clip(normalized_u, -1.0, 1.0) * cfg.max_torque
    # theta=pi is upright. This is the classic underactuated pendulum equation.
    omega_dot = (3.0 * cfg.gravity / (2.0 * cfg.length)) * np.sin(theta)
    omega_dot += 3.0 * torque / (cfg.mass * cfg.length**2)
    next_omega = np.clip(omega + cfg.dt * omega_dot, -cfg.max_speed, cfg.max_speed)
    next_theta = wrap_angle(theta + cfg.dt * next_omega)
    return np.stack([next_theta, next_omega], axis=-1).astype(np.float32)


def running_cost(states: np.ndarray, normalized_u: np.ndarray, cfg: PendulumConfig) -> np.ndarray:
    theta = states[..., 0]
    omega = states[..., 1]
    err = wrap_angle(theta - math.pi)
    torque = np.clip(normalized_u, -1.0, 1.0) * cfg.max_torque
    return err**2 + 0.1 * omega**2 + 0.001 * torque**2


def rollout_cost(
    initial_states: np.ndarray,
    action_knots: np.ndarray,
    cfg: PendulumConfig,
) -> np.ndarray:
    """Vectorized finite-horizon cost for batches of action sequences.

    initial_states has shape (..., 2), action_knots has shape (..., knots).
    The leading dimensions must broadcast exactly.
    """
    states = np.asarray(initial_states, dtype=np.float32).copy()
    actions = expand_knots(np.asarray(action_knots, dtype=np.float32), cfg)
    total = np.zeros(actions.shape[:-1], dtype=np.float32)
    for h in range(cfg.horizon_steps):
        u = actions[..., h]
        total += running_cost(states, u, cfg).astype(np.float32)
        states = dynamics_step(states, u, cfg)
    err = wrap_angle(states[..., 0] - math.pi)
    total += 4.0 * err**2 + 0.2 * states[..., 1] ** 2
    return total.astype(np.float32)
