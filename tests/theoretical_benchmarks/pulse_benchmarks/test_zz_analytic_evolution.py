"""T76 — Theoretical benchmark: constant ZZ matches exact diagonal phase exp(-i J_rad ZZ t)."""

import numpy as np

from simulation.stimulus.hardware.pulse_physics.control_pulse_model import ControlPulseEnvelope
from simulation.stimulus.hardware.pulse_physics.dynamics_backend import evolve_unitary
from simulation.stimulus.hardware.pulse_physics.zz_coupling_model import ZZCouplingSpec


def test_zz_analytic_diagonal_phases() -> None:
    zz_hz = 2.0e5
    dur = 3.0e-7
    phi = 2.0 * np.pi * zz_hz * dur
    H = ZZCouplingSpec(zz_hz=zz_hz).hamiltonian_rad_s()
    res = evolve_unitary(H, np.zeros_like(H), ControlPulseEnvelope("zero", dur), timesteps=12, check_convergence=False)
    expected = np.diag([np.exp(-1j * phi), np.exp(1j * phi), np.exp(1j * phi), np.exp(-1j * phi)])
    assert np.allclose(res.unitary, expected, atol=1e-12)
