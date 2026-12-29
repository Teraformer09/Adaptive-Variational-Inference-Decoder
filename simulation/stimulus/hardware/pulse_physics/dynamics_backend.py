"""
Isolated Dynamics Backend (Layer 1 — WP 2.4).

Decouples Hamiltonian time evolution from Qiskit Runtime & Aer. Uses exact
midpoint matrix-exponential propagation via `scipy.linalg.expm` so Stage 2 runs
deterministically even when `qiskit-dynamics` is not co-installed with Qiskit 2.x.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.linalg import expm

from simulation.stimulus.hardware.pulse_physics.control_pulse_model import ControlPulseEnvelope
from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import assert_hermitian


@dataclass(frozen=True)
class DynamicsEvolutionResult:
    unitary: np.ndarray
    duration_s: float
    timesteps: int
    hermiticity_defect: float
    unitarity_defect: float
    trace_defect: float
    convergence_error_2x: float
    solver_name: str

    def diagnostics_dict(self) -> Dict[str, object]:
        return {
            "duration_s": self.duration_s,
            "timesteps": self.timesteps,
            "hermiticity_defect": self.hermiticity_defect,
            "unitarity_defect": self.unitarity_defect,
            "trace_defect": self.trace_defect,
            "convergence_error_2x": self.convergence_error_2x,
            "solver_name": self.solver_name,
        }


def _integrate_midpoint(
    H_drift: np.ndarray,
    H_drive: np.ndarray,
    envelope: ControlPulseEnvelope,
    n_steps: int,
) -> tuple[np.ndarray, float]:
    dim = H_drift.shape[0]
    dt = envelope.duration_s / n_steps
    U = np.eye(dim, dtype=np.complex128)
    max_herm_err = 0.0
    for k in range(n_steps):
        t_mid = (k + 0.5) * dt
        H_t = H_drift + envelope.evaluate(t_mid) * H_drive
        err = float(np.linalg.norm(H_t - H_t.conj().T, ord="fro"))
        if err > max_herm_err:
            max_herm_err = err
        step_U = expm(-1j * H_t * dt)
        U = step_U @ U
    return U, max_herm_err


def evolve_unitary(
    H_drift: np.ndarray,
    H_drive: np.ndarray,
    envelope: ControlPulseEnvelope,
    *,
    timesteps: int = 40,
    hermiticity_tol: float = 1.0e-12,
    unitarity_tol: float = 1.0e-10,
    check_convergence: bool = True,
) -> DynamicsEvolutionResult:
    if timesteps < 1:
        raise ValueError(f"timesteps must be >= 1, got {timesteps}")
    assert_hermitian(H_drift, tol=hermiticity_tol, label="H_drift")
    assert_hermitian(H_drive, tol=hermiticity_tol, label="H_drive")

    dim = H_drift.shape[0]
    U, max_herm = _integrate_midpoint(H_drift, H_drive, envelope, timesteps)
    unitarity_defect = float(np.linalg.norm(U.conj().T @ U - np.eye(dim), ord="fro"))
    trace_defect = float(abs(np.trace(U.conj().T @ U) / dim - 1.0))

    if unitarity_defect > unitarity_tol:
        raise ValueError(f"Unitarity violation: ||U†U - I||_F = {unitarity_defect:.3e}")

    conv_err = 0.0
    if check_convergence:
        U_fine, _ = _integrate_midpoint(H_drift, H_drive, envelope, timesteps * 2)
        conv_err = float(np.linalg.norm(U_fine - U, ord="fro"))

    return DynamicsEvolutionResult(
        unitary=U,
        duration_s=envelope.duration_s,
        timesteps=timesteps,
        hermiticity_defect=max_herm,
        unitarity_defect=unitarity_defect,
        trace_defect=trace_defect,
        convergence_error_2x=conv_err,
        solver_name="scipy_midpoint_expm",
    )
