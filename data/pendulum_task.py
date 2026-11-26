"""Pendulum swing-up task (public simulator for training controllers).

Mirrors the paper's smallest example (hydrax/MuJoCo pendulum, Appendix II):
a 1 kg, 1 m pendulum with a +-2 N m torque limit, so it cannot lift itself
straight up and must pump energy.  50 Hz control; plans are five
zero-order-hold knots over a 0.5 s horizon.

Angle convention: theta = 0 hangs straight down (stable rest), theta = pi is
upright (the unstable target).  Initial states cover the whole circle with
angular velocity in [-8, 8] rad/s, as in the paper's training environment.
Actions are normalized torques in [-1, 1].

The task cost is the paper's: 2 - 2 cos(angle error) + 0.01 omega^2 +
0.001 u^2 per step, plus a terminal term without the action penalty.

This module is a public copy of the task for training.  The scored
evaluation uses its own private copy under eval/, so editing this file
changes nothing about how a controller is scored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

OBS_DIM = 3


@dataclass(frozen=True)
class PendulumConfig:
    dt: float = 0.02
    max_torque: float = 2.0
    gravity: float = 9.81
    mass: float = 1.0
    length: float = 1.0
    max_speed: float = 20.0  # numerical safety clip, far above reachable speeds
    horizon_seconds: float = 0.5
    knots: int = 5
    control_hz: int = 50

    @property
    def horizon_steps(self) -> int:
        return int(round(self.horizon_seconds / self.dt))

    @property
    def steps_per_knot(self) -> int:
        return self.horizon_steps // self.knots


TaskConfig = PendulumConfig


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def observe(states: np.ndarray) -> np.ndarray:
    """Observation [sin(theta), cos(theta), theta_dot]."""
    states = np.asarray(states, dtype=np.float32)
    theta = states[..., 0]
    omega = states[..., 1]
    return np.stack([np.sin(theta), np.cos(theta), omega], axis=-1).astype(np.float32)


def sample_initial_states(n: int, rng: np.random.Generator) -> np.ndarray:
    theta = rng.uniform(-math.pi, math.pi, size=n)
    omega = rng.uniform(-8.0, 8.0, size=n)
    return np.stack([theta, omega], axis=-1).astype(np.float32)


def upright_error(states: np.ndarray) -> np.ndarray:
    return wrap_angle(np.asarray(states)[..., 0] - math.pi)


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
    # Uniform rod about its pivot; gravity pulls theta back toward 0 (down).
    omega_dot = -(3.0 * cfg.gravity / (2.0 * cfg.length)) * np.sin(theta)
    omega_dot = omega_dot + 3.0 * torque / (cfg.mass * cfg.length**2)
    next_omega = np.clip(omega + cfg.dt * omega_dot, -cfg.max_speed, cfg.max_speed)
    next_theta = wrap_angle(theta + cfg.dt * next_omega)
    return np.stack([next_theta, next_omega], axis=-1).astype(np.float32)


def running_cost(states: np.ndarray, normalized_u: np.ndarray, cfg: PendulumConfig) -> np.ndarray:
    u = np.clip(normalized_u, -1.0, 1.0)
    err = upright_error(states)
    return (2.0 - 2.0 * np.cos(err)) + 0.01 * states[..., 1] ** 2 + 0.001 * u**2


def terminal_cost(states: np.ndarray, cfg: PendulumConfig) -> np.ndarray:
    err = upright_error(states)
    return (2.0 - 2.0 * np.cos(err)) + 0.01 * states[..., 1] ** 2


def rollout_cost(initial_states: np.ndarray, action_knots: np.ndarray, cfg: PendulumConfig) -> np.ndarray:
    """Finite-horizon cost of action-knot sequences.

    initial_states has shape (..., 2) and action_knots (..., knots); the leading
    dimensions must match after broadcasting.
    """
    action_knots = np.asarray(action_knots, dtype=np.float32)
    lead = action_knots.shape[:-1]
    states = np.broadcast_to(np.asarray(initial_states, dtype=np.float32), lead + (2,)).astype(np.float32)
    actions = expand_knots(action_knots, cfg)
    total = np.zeros(lead, dtype=np.float32)
    for h in range(cfg.horizon_steps):
        u = actions[..., h]
        total += running_cost(states, u, cfg).astype(np.float32)
        states = dynamics_step(states, u, cfg)
    total += terminal_cost(states, cfg).astype(np.float32)
    return total
