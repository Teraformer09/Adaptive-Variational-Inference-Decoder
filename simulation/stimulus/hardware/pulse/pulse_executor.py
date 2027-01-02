"""
Time-Dependent Pulse Hamiltonian Executor (AVID V4 — Layer 1B / WP 2).

Evolves U(t1, t0) = T exp[-i ∫ (H_ctrl(t) + H_XT(t) + H_drift(t)) dt] over a
scheduled pair edge using time-varying J_ij(t) ZZ, K_ij(t) XX, and L_ij(t) XZ
couplings, delegating Hermiticity/unitarity checks to `pulse_physics/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.linalg import expm

from simulation.stimulus.hardware.pulse_physics.coherent_error_model import (
    summarize_coherent_vs_pauli,
)
from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import (
    assert_hermitian,
    kron_pauli,
)


@dataclass(frozen=True)
class TimeVaryingPulseEvolution:
    pair: tuple[int, int]
    duration_s: float
    timesteps: int
    unitary: np.ndarray
    unitarity_defect: float
    trace_defect: float
    convergence_error_2x: float
    error_summary: Dict[str, object]


def _evolve_tv(
    duration_s: float,
    drive_hz: np.ndarray,
    zz_hz: np.ndarray,
    xx_hz: np.ndarray,
    xz_hz: np.ndarray,
) -> np.ndarray:
    n = len(drive_hz)
    dt = duration_s / n
    two_pi = 2.0 * np.pi
    XI = kron_pauli("XI")
    ZZ = kron_pauli("ZZ")
    XX = kron_pauli("XX")
    XZ = kron_pauli("XZ")
    U = np.eye(4, dtype=np.complex128)
    for k in range(n):
        H = two_pi * (
            0.5 * float(drive_hz[k]) * XI
            + float(zz_hz[k]) * ZZ
            + float(xx_hz[k]) * XX
            + float(xz_hz[k]) * XZ
        )
        assert_hermitian(H, label=f"H_step_{k}")
        U = expm(-1j * H * dt) @ U
    return U


def execute_time_varying_pulse_pair(
    pair: tuple[int, int],
    *,
    duration_s: float = 5.2e-7,
    drive_amp_hz: float = 5.0e5,
    zz_hz_series: np.ndarray | None = None,
    xx_hz_series: np.ndarray | None = None,
    xz_hz_series: np.ndarray | None = None,
    timesteps: int = 24,
) -> TimeVaryingPulseEvolution:
    n = int(timesteps)
    t_norm = np.linspace(0.0, 1.0, n)
    drive = drive_amp_hz * np.exp(-0.5 * ((t_norm - 0.5) / 0.25) ** 2)
    zeros = np.zeros(n, dtype=float)
    zz = np.asarray(zz_hz_series, dtype=float) if zz_hz_series is not None else zeros
    xx = np.asarray(xx_hz_series, dtype=float) if xx_hz_series is not None else zeros
    xz = np.asarray(xz_hz_series, dtype=float) if xz_hz_series is not None else zeros
    if not (len(zz) == len(xx) == len(xz) == n):
        raise ValueError("Time-varying coupling series lengths must match timesteps")

    # Convergence check at 2x resolution via midpoint interpolation (second-order accurate)
    t_mid_1 = (np.arange(n, dtype=float) + 0.5) / n
    t_mid_2 = (np.arange(2 * n, dtype=float) + 0.5) / (2 * n)
    drive_1 = drive_amp_hz * np.exp(-0.5 * ((t_mid_1 - 0.5) / 0.25) ** 2)
    drive_2 = drive_amp_hz * np.exp(-0.5 * ((t_mid_2 - 0.5) / 0.25) ** 2)
    zz_1 = np.interp(t_mid_1, t_norm, zz)
    xx_1 = np.interp(t_mid_1, t_norm, xx)
    xz_1 = np.interp(t_mid_1, t_norm, xz)
    zz_2 = np.interp(t_mid_2, t_norm, zz)
    xx_2 = np.interp(t_mid_2, t_norm, xx)
    xz_2 = np.interp(t_mid_2, t_norm, xz)
    U_ideal = _evolve_tv(duration_s, drive_1, zeros, zeros, zeros)
    U_actual = _evolve_tv(duration_s, drive_1, zz_1, xx_1, xz_1)
    udef = float(np.linalg.norm(U_actual.conj().T @ U_actual - np.eye(4), ord="fro"))
    tdef = float(abs(np.trace(U_actual.conj().T @ U_actual) / 4.0 - 1.0))
    U_fine = _evolve_tv(duration_s, drive_2, zz_2, xx_2, xz_2)
    conv = float(np.linalg.norm(U_fine - U_actual, ord="fro"))

    return TimeVaryingPulseEvolution(
        pair=(int(pair[0]), int(pair[1])),
        duration_s=duration_s,
        timesteps=n,
        unitary=U_actual,
        unitarity_defect=udef,
        trace_defect=tdef,
        convergence_error_2x=conv,
        error_summary=summarize_coherent_vs_pauli(U_ideal, U_actual),
    )
