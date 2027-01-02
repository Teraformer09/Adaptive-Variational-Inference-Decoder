"""T75 — Theoretical benchmark: resonant single-qubit Rabi oscillation matches sin²(π Ω t)."""

import numpy as np

from simulation.stimulus.hardware.pulse_physics.control_pulse_model import ControlPulseEnvelope
from simulation.stimulus.hardware.pulse_physics.dynamics_backend import evolve_unitary
from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import TwoQubitHamiltonianSpec


def test_single_qubit_rabi_matches_analytic_formula() -> None:
    omega_hz = 1.0e6  # Rabi frequency
    # pi-pulse duration T = 1 / (2 * omega_hz)
    for frac in (0.25, 0.5, 1.0):
        dur = frac / (2.0 * omega_hz)
        spec = TwoQubitHamiltonianSpec(drive_amp_q0_hz=omega_hz)
        env = ControlPulseEnvelope(shape="constant", duration_s=dur)
        res = evolve_unitary(spec.build_drift(), spec.build_drive_operator(), env, timesteps=20, check_convergence=False)
        psi0 = np.array([1, 0, 0, 0], dtype=np.complex128)
        psi = res.unitary @ psi0
        p_excited = float(np.abs(psi[2]) ** 2)  # |10>
        expected = float(np.sin(np.pi * omega_hz * dur) ** 2)
        assert np.isclose(p_excited, expected, atol=1e-10)
