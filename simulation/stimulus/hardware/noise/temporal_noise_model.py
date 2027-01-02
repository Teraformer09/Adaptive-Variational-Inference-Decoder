"""Temporal Drift, Burst & Seeded Regime-Transition Model (AVID V4 — WP 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

REGIMES = ("R_S", "R_P", "R_B", "R_M")


@dataclass(frozen=True)
class RegimeSchedule:
    n_epochs: int
    labels: Tuple[str, ...]        # one of REGIMES per epoch
    noise_scale: np.ndarray        # multiplicative burst/drift envelope
    pair_active: np.ndarray        # bool mask per epoch

    def transition_epochs(self) -> List[int]:
        return [t for t in range(1, self.n_epochs) if self.labels[t] != self.labels[t - 1]]


def build_regime_schedule(
    n_epochs: int,
    *,
    mode: str = "mixed_transitions",
    seed: int = 2026,
    burst_multiplier: float = 4.0,
) -> RegimeSchedule:
    rng = np.random.default_rng(seed)
    labels: List[str] = []
    scales = np.ones(n_epochs, dtype=float)
    pair_on = np.zeros(n_epochs, dtype=bool)

    if mode == "stationary_single":
        labels = ["R_S"] * n_epochs
    elif mode == "pair_crosstalk":
        labels = ["R_P"] * n_epochs
        pair_on[:] = True
    elif mode == "burst":
        for t in range(n_epochs):
            if n_epochs // 3 <= t < (2 * n_epochs) // 3:
                labels.append("R_B")
                scales[t] = burst_multiplier
                pair_on[t] = True
            else:
                labels.append("R_S")
    elif mode == "mixed_transitions":
        q = max(1, n_epochs // 4)
        for t in range(n_epochs):
            if t < q:
                labels.append("R_S")
            elif t < 2 * q:
                labels.append("R_P")
                pair_on[t] = True
            elif t < 3 * q:
                labels.append("R_B")
                scales[t] = burst_multiplier
                pair_on[t] = True
            else:
                labels.append("R_M")
                scales[t] = 1.5 + 0.3 * float(np.sin(2.0 * np.pi * t / max(q, 1)))
                pair_on[t] = True
    else:
        raise ValueError(f"Unsupported regime mode '{mode}'")

    # Subtle reproducible drift
    scales = np.maximum(0.5, scales + rng.normal(0.0, 0.03, size=n_epochs))
    return RegimeSchedule(n_epochs=n_epochs, labels=tuple(labels), noise_scale=scales, pair_active=pair_on)
