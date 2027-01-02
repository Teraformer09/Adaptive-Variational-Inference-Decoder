"""Hamiltonian Model & Hermiticity Checks (Layer 1 — WP 2.4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

PAULI_1Q: Dict[str, np.ndarray] = {
    "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def kron_pauli(label: str) -> np.ndarray:
    mat = np.array([[1.0]], dtype=np.complex128)
    for ch in label.upper():
        mat = np.kron(mat, PAULI_1Q[ch])
    return mat


def hermiticity_error(H: np.ndarray) -> float:
    return float(np.linalg.norm(H - H.conj().T, ord="fro"))


def assert_hermitian(H: np.ndarray, *, tol: float = 1.0e-12, label: str = "H") -> None:
    err = hermiticity_error(H)
    if err > tol:
        raise ValueError(f"Hamiltonian '{label}' is not Hermitian: ||H - H†||_F = {err:.3e} > {tol:.3e}")


@dataclass(frozen=True)
class TwoQubitHamiltonianSpec:
    detuning_q0_hz: float = 0.0
    detuning_q1_hz: float = 0.0
    drive_amp_q0_hz: float = 0.0
    drive_amp_q1_hz: float = 0.0
    zz_hz: float = 0.0
    xx_hz: float = 0.0
    xz_hz: float = 0.0
    provenance_label: str = "declared_synthetic_assumption"

    def build_drift(self, *, tol: float = 1.0e-12) -> np.ndarray:
        """Build static drift Hamiltonian in rad/s: 2*pi*(w0 Z_0/2 + w1 Z_1/2 + J_zz Z_0 Z_1 + ...)."""
        scale = 2.0 * np.pi
        H = np.zeros((4, 4), dtype=np.complex128)
        if self.detuning_q0_hz != 0.0:
            H += scale * 0.5 * self.detuning_q0_hz * kron_pauli("ZI")
        if self.detuning_q1_hz != 0.0:
            H += scale * 0.5 * self.detuning_q1_hz * kron_pauli("IZ")
        if self.zz_hz != 0.0:
            H += scale * self.zz_hz * kron_pauli("ZZ")
        if self.xx_hz != 0.0:
            H += scale * self.xx_hz * kron_pauli("XX")
        if self.xz_hz != 0.0:
            H += scale * self.xz_hz * kron_pauli("XZ")
        assert_hermitian(H, tol=tol, label="drift")
        return H

    def build_drive_operator(self, *, tol: float = 1.0e-12) -> np.ndarray:
        scale = 2.0 * np.pi
        H_d = np.zeros((4, 4), dtype=np.complex128)
        if self.drive_amp_q0_hz != 0.0:
            H_d += scale * 0.5 * self.drive_amp_q0_hz * kron_pauli("XI")
        if self.drive_amp_q1_hz != 0.0:
            H_d += scale * 0.5 * self.drive_amp_q1_hz * kron_pauli("IX")
        assert_hermitian(H_d, tol=tol, label="drive")
        return H_d
