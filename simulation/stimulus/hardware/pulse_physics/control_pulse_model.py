"""Control Pulse Envelopes (Layer 1 — WP 2.4; zero qiskit.pulse dependency)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ControlPulseEnvelope:
    shape: str                  # "constant" | "gaussian" | "zero"
    duration_s: float
    sigma_frac: float = 0.25    # Gaussian sigma relative to duration

    def evaluate(self, t_s: float) -> float:
        if self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be > 0, got {self.duration_s}")
        if self.shape == "zero":
            return 0.0
        if self.shape == "constant":
            return 1.0 if 0.0 <= t_s <= self.duration_s else 0.0
        if self.shape == "gaussian":
            center = 0.5 * self.duration_s
            sigma = max(self.sigma_frac * self.duration_s, 1.0e-15)
            return float(np.exp(-0.5 * ((t_s - center) / sigma) ** 2))
        raise ValueError(f"Unsupported pulse shape '{self.shape}'")
