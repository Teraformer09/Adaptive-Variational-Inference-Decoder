"""Sparse Connectivity-Constrained AR(1) ZZ/XX/XZ Spatial Crosstalk Generator (AVID V4 — WP 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from simulation.stimulus.hardware.noise.noise_process_generator import generate_ar1_series


@dataclass(frozen=True)
class SparseCouplingTrajectories:
    edges: Tuple[Tuple[int, int], ...]
    zz_hz: np.ndarray          # shape (n_edges, n_steps)
    xx_hz: np.ndarray          # shape (n_edges, n_steps)
    xz_hz: np.ndarray          # shape (n_edges, n_steps)
    provenance_label: str = "declared_synthetic_ar1"


def generate_sparse_coupling_trajectories(
    allowed_edges: Sequence[Tuple[int, int]],
    *,
    n_steps: int,
    active_k: int = 4,
    zz_mean_hz: float = 1.8e5,
    xx_mean_hz: float = 3.0e4,
    xz_mean_hz: float = 1.5e4,
    rho: float = 0.85,
    sigma_frac: float = 0.25,
    seed: int = 2026,
) -> SparseCouplingTrajectories:
    uniq = sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in allowed_edges if a != b})
    if not uniq:
        raise ValueError("allowed_edges must be non-empty")
    k = min(max(1, int(active_k)), len(uniq))
    rng = np.random.default_rng(seed)
    chosen_idx = sorted(rng.choice(len(uniq), size=k, replace=False).tolist())
    chosen = tuple(uniq[i] for i in chosen_idx)

    zz = np.stack([
        generate_ar1_series(n_steps, mean=zz_mean_hz, rho=rho, sigma=zz_mean_hz * sigma_frac, seed=seed + 101 + i)
        for i in range(k)
    ], axis=0)
    xx = np.stack([
        generate_ar1_series(n_steps, mean=xx_mean_hz, rho=rho, sigma=xx_mean_hz * sigma_frac, seed=seed + 201 + i)
        for i in range(k)
    ], axis=0)
    xz = np.stack([
        generate_ar1_series(n_steps, mean=xz_mean_hz, rho=rho, sigma=xz_mean_hz * sigma_frac, seed=seed + 301 + i)
        for i in range(k)
    ], axis=0)
    return SparseCouplingTrajectories(edges=chosen, zz_hz=zz, xx_hz=xx, xz_hz=xz)
