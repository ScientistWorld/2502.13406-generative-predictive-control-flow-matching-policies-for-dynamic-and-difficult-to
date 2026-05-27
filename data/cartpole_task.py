"""Cart-pole balancing task for the GPC reproduction.

This mirrors the paper's cart-pole setting at the level needed for a compact
clean-room benchmark: observation size 5, 50 Hz control, a 1.0 second horizon,
and ten zero-order-hold action knots. The pole angle is represented so that
theta = pi is upright and theta = 0 is the hanging configuration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CartPoleConfig:
    dt: float = 0.02
    gravity: float = 9.81
    cart_mass: float = 1.0
    pole_mass: float = 0.1
    half_length: float = 0.5
    max_force: float = 10.0
    max_cart_speed: float = 6.0
    max_pole_speed: float = 12.0
    horizon_seconds: float = 1.0
    knots: int = 10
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
    x = states[..., 0]
    theta = states[..., 2]
    x_dot = states[..., 1]
    theta_dot = states[..., 3]
    return np.stack([np.sin(theta), np.cos(theta), x, x_dot, theta_dot], axis=-1).astype(np.float32)


def sample_initial_states(n: int, rng: np.random.Generator) -> np.ndarray:
    x = rng.uniform(-0.15, 0.15, size=n).astype(np.float32)
    x_dot = rng.uniform(-0.25, 0.25, size=n).astype(np.float32)
    theta = (math.pi + rng.uniform(-0.75, 0.75, size=n)).astype(np.float32)
    theta_dot = rng.uniform(-0.4, 0.4, size=n).astype(np.float32)
    return np.stack([x, x_dot, theta, theta_dot], axis=-1)


def expand_knots(action_knots: np.ndarray, cfg: CartPoleConfig) -> np.ndarray:
    repeated = np.repeat(action_knots, cfg.steps_per_knot, axis=-1)
    if repeated.shape[-1] < cfg.horizon_steps:
        pad = cfg.horizon_steps - repeated.shape[-1]
        repeated = np.concatenate([repeated, np.repeat(repeated[..., -1:], pad, axis=-1)], axis=-1)
    return repeated[..., : cfg.horizon_steps]


def dynamics_step(states: np.ndarray, normalized_u: np.ndarray, cfg: CartPoleConfig) -> np.ndarray:
    states = np.asarray(states, dtype=np.float32)
    x = states[..., 0]
    x_dot = states[..., 1]
    theta = states[..., 2]
    theta_dot = states[..., 3]

    force = np.clip(normalized_u, -1.0, 1.0) * cfg.max_force
    phi = wrap_angle(theta - math.pi)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    total_mass = cfg.cart_mass + cfg.pole_mass
    polemass_length = cfg.pole_mass * cfg.half_length

    temp = (force + polemass_length * theta_dot**2 * sin_phi) / total_mass
    denom = cfg.half_length * (4.0 / 3.0 - cfg.pole_mass * cos_phi**2 / total_mass)
    theta_acc = (cfg.gravity * sin_phi - cos_phi * temp) / denom
    x_acc = temp - polemass_length * theta_acc * cos_phi / total_mass

    next_x_dot = np.clip(x_dot + cfg.dt * x_acc, -cfg.max_cart_speed, cfg.max_cart_speed)
    next_theta_dot = np.clip(theta_dot + cfg.dt * theta_acc, -cfg.max_pole_speed, cfg.max_pole_speed)
    next_x = x + cfg.dt * next_x_dot
    next_theta = wrap_angle(theta + cfg.dt * next_theta_dot)
    return np.stack([next_x, next_x_dot, next_theta, next_theta_dot], axis=-1).astype(np.float32)


def running_cost(states: np.ndarray, normalized_u: np.ndarray, cfg: CartPoleConfig) -> np.ndarray:
    x = states[..., 0]
    x_dot = states[..., 1]
    theta = states[..., 2]
    theta_dot = states[..., 3]
    err = wrap_angle(theta - math.pi)
    force = np.clip(normalized_u, -1.0, 1.0) * cfg.max_force
    return err**2 + 0.2 * x**2 + 0.02 * x_dot**2 + 0.05 * theta_dot**2 + 0.0005 * force**2


def rollout_cost(initial_states: np.ndarray, action_knots: np.ndarray, cfg: CartPoleConfig) -> np.ndarray:
    states = np.asarray(initial_states, dtype=np.float32).copy()
    actions = expand_knots(np.asarray(action_knots, dtype=np.float32), cfg)
    total = np.zeros(actions.shape[:-1], dtype=np.float32)
    for h in range(cfg.horizon_steps):
        u = actions[..., h]
        total += running_cost(states, u, cfg).astype(np.float32)
        states = dynamics_step(states, u, cfg)
    err = wrap_angle(states[..., 2] - math.pi)
    total += 6.0 * err**2 + 0.4 * states[..., 0] ** 2 + 0.2 * states[..., 3] ** 2
    return total.astype(np.float32)
