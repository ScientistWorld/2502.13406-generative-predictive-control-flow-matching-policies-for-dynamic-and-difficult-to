"""Cart-pole swing-up task (public simulator for training controllers).

Mirrors the paper's cart-pole example (hydrax/MuJoCo cart-pole, Appendix II):
a 1 kg cart on a +-1.8 m track pushed by a +-10 N force, carrying an
unactuated 0.1 kg, 1 m pole.  The task is to swing the pole up from any
configuration and balance it.  50 Hz control; plans are ten
zero-order-hold knots over a 1.0 s horizon.

Angle convention: theta = pi is upright (the unstable target), theta = 0
hangs down.  Initial states follow the paper's training environment: pole
angle anywhere on the circle, cart position in [-1.8, 1.8] m, cart and pole
velocities in [-2, 2].  Actions are normalized cart forces in [-1, 1].

The task cost is the paper's: (2 - 2 cos(angle error)) + x^2 +
0.01 (x_dot^2 + theta_dot^2) + 0.01 u^2 per step, and a terminal term that
weights the upright error by 10 and drops the action penalty.

This module is a public copy of the task for training.  The scored
evaluation uses its own private copy under eval/, so editing this file
changes nothing about how a controller is scored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

OBS_DIM = 5


@dataclass(frozen=True)
class CartPoleConfig:
    dt: float = 0.02
    gravity: float = 9.81
    cart_mass: float = 1.0
    pole_mass: float = 0.1
    half_length: float = 0.5
    max_force: float = 10.0
    track_limit: float = 1.8
    max_cart_speed: float = 10.0  # numerical safety clips
    max_pole_speed: float = 25.0
    horizon_seconds: float = 1.0
    knots: int = 10
    control_hz: int = 50

    @property
    def horizon_steps(self) -> int:
        return int(round(self.horizon_seconds / self.dt))

    @property
    def steps_per_knot(self) -> int:
        return self.horizon_steps // self.knots


TaskConfig = CartPoleConfig


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def observe(states: np.ndarray) -> np.ndarray:
    """Observation [sin(theta), cos(theta), x, x_dot, theta_dot]."""
    states = np.asarray(states, dtype=np.float32)
    x = states[..., 0]
    x_dot = states[..., 1]
    theta = states[..., 2]
    theta_dot = states[..., 3]
    return np.stack([np.sin(theta), np.cos(theta), x, x_dot, theta_dot], axis=-1).astype(np.float32)


def sample_initial_states(n: int, rng: np.random.Generator) -> np.ndarray:
    x = rng.uniform(-1.8, 1.8, size=n)
    x_dot = rng.uniform(-2.0, 2.0, size=n)
    theta = rng.uniform(-math.pi, math.pi, size=n)
    theta_dot = rng.uniform(-2.0, 2.0, size=n)
    return np.stack([x, x_dot, theta, theta_dot], axis=-1).astype(np.float32)


def upright_error(states: np.ndarray) -> np.ndarray:
    return wrap_angle(np.asarray(states)[..., 2] - math.pi)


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
    phi = wrap_angle(theta - math.pi)  # deviation from upright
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
    # Track end stops: the cart stops dead at +-track_limit.
    hit = np.abs(next_x) > cfg.track_limit
    next_x = np.clip(next_x, -cfg.track_limit, cfg.track_limit)
    next_x_dot = np.where(hit, 0.0, next_x_dot)
    next_theta = wrap_angle(theta + cfg.dt * next_theta_dot)
    return np.stack([next_x, next_x_dot, next_theta, next_theta_dot], axis=-1).astype(np.float32)


def running_cost(states: np.ndarray, normalized_u: np.ndarray, cfg: CartPoleConfig) -> np.ndarray:
    u = np.clip(normalized_u, -1.0, 1.0)
    err = upright_error(states)
    x = states[..., 0]
    vel = states[..., 1] ** 2 + states[..., 3] ** 2
    return (2.0 - 2.0 * np.cos(err)) + x**2 + 0.01 * vel + 0.01 * u**2


def terminal_cost(states: np.ndarray, cfg: CartPoleConfig) -> np.ndarray:
    err = upright_error(states)
    x = states[..., 0]
    vel = states[..., 1] ** 2 + states[..., 3] ** 2
    return 10.0 * (2.0 - 2.0 * np.cos(err)) + x**2 + 0.01 * vel


def rollout_cost(initial_states: np.ndarray, action_knots: np.ndarray, cfg: CartPoleConfig) -> np.ndarray:
    action_knots = np.asarray(action_knots, dtype=np.float32)
    lead = action_knots.shape[:-1]
    states = np.broadcast_to(np.asarray(initial_states, dtype=np.float32), lead + (4,)).astype(np.float32)
    actions = expand_knots(action_knots, cfg)
    total = np.zeros(lead, dtype=np.float32)
    for h in range(cfg.horizon_steps):
        u = actions[..., h]
        total += running_cost(states, u, cfg).astype(np.float32)
        states = dynamics_step(states, u, cfg)
    total += terminal_cost(states, cfg).astype(np.float32)
    return total
