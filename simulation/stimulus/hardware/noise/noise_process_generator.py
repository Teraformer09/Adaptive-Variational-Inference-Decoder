"""Seeded AR(1) and Ornstein-Uhlenbeck Stochastic Process Generator (AVID V4 — WP 3)."""

from __future__ import annotations

import numpy as np


def generate_ar1_series(
    n_steps: int,
    *,
    mean: float,
    rho: float,
    sigma: float,
    seed: int,
    clip_min: float = 0.0,
    stationary_init: bool = True,
) -> np.ndarray:
    """
    Seeded AR(1) process where `sigma` is the STATIONARY standard deviation:
      x[t] = mean + rho * (x[t-1] - mean) + sigma * sqrt(1 - rho^2) * N(0, 1).
    When `stationary_init=True` (default), draws x[0] from N(mean, sigma^2) so
    the series is immediately stationary without warm-up transient bias.
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if not (-1.0 < rho < 1.0):
        raise ValueError(f"AR(1) rho must satisfy -1 < rho < 1, got {rho}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    rng = np.random.default_rng(seed)
    x = np.zeros(n_steps, dtype=float)
    x[0] = rng.normal(0.0, sigma) if stationary_init else 0.0
    innov_std = sigma * np.sqrt(max(1.0 - rho * rho, 1.0e-12))
    for t in range(1, n_steps):
        x[t] = rho * x[t - 1] + rng.normal(0.0, innov_std)
    out = mean + x
    return np.maximum(clip_min, out) if clip_min is not None else out


def generate_ou_series(
    n_steps: int,
    *,
    mean: float,
    theta: float,
    sigma: float,
    dt: float,
    seed: int,
    clip_min: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.full(n_steps, mean, dtype=float)
    sqrt_dt = np.sqrt(max(dt, 1.0e-12))
    for t in range(1, n_steps):
        x[t] = x[t - 1] + theta * (mean - x[t - 1]) * dt + sigma * sqrt_dt * rng.normal()
    return np.maximum(clip_min, x)
