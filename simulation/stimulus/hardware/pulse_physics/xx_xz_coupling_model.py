"""Explicit XX / XZ Coupling Model (Layer 1 — WP 2.4)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import assert_hermitian, kron_pauli


@dataclass(frozen=True)
class XXXZCouplingSpec:
    xx_hz: float = 0.0
    xz_hz: float = 0.0
    provenance_label: str = "declared_synthetic_assumption"

    def hamiltonian_rad_s(self) -> np.ndarray:
        scale = 2.0 * np.pi
        H = scale * (self.xx_hz * kron_pauli("XX") + self.xz_hz * kron_pauli("XZ"))
        assert_hermitian(H, label="XX_XZ_coupling")
        return H
