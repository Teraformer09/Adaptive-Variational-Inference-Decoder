"""T16 — Constant-H evolution matches exact matrix exponential and preserves unitarity."""

import numpy as np
from scipy.linalg import expm

from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair
from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import kron_pauli


def test_constant_zz_matches_expm_reference() -> None:
    n = 16
    dur = 2.0e-7
    zz_val = 2.5e5
    ev = execute_time_varying_pulse_pair(
        (0, 1),
        duration_s=dur,
        drive_amp_hz=0.0,
        zz_hz_series=np.full(n, zz_val),
        timesteps=n,
    )
    U_ref = expm(-1j * (2.0 * np.pi * zz_val * kron_pauli("ZZ")) * dur)
    assert np.allclose(ev.unitary, U_ref, atol=1e-12)
    assert ev.unitarity_defect < 1e-12
    assert ev.trace_defect < 1e-12
