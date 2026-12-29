"""Residual ZZ Coupling Model (Layer 1 — WP 2.4)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import assert_hermitian, kron_pauli


@dataclass(frozen=True)
class ZZCouplingSpec:
    zz_hz: float
    provenance_label: str = "declared_synthetic_assumption"

    def hamiltonian_rad_s(self) -> np.ndarray:
        H = (2.0 * np.pi * self.zz_hz) * kron_pauli("ZZ")
        assert_hermitian(H, label="ZZ_coupling")
        return H
