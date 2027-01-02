"""T77 — Theoretical benchmark: XX coupling creates Bell entanglement; zero coupling stays separable."""

import numpy as np

from simulation.stimulus.hardware.pulse_physics.control_pulse_model import ControlPulseEnvelope
from simulation.stimulus.hardware.pulse_physics.dynamics_backend import evolve_unitary
from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import TwoQubitHamiltonianSpec


def _concurrence(psi: np.ndarray) -> float:
    return float(min(1.0, 2.0 * abs(psi[0] * psi[3] - psi[1] * psi[2])))


def test_entangling_xx_vs_separable_zero_coupling() -> None:
    psi0 = np.array([1, 0, 0, 0], dtype=np.complex128)
    # Zero coupling stays separable (concurrence == 0)
    zspec = TwoQubitHamiltonianSpec()
    u0 = evolve_unitary(zspec.build_drift(), zspec.build_drive_operator(), ControlPulseEnvelope("zero", 5e-7), timesteps=10, check_convergence=False).unitary
    assert np.isclose(_concurrence(u0 @ psi0), 0.0, atol=1e-12)

    # Quarter-period XX: 2*pi*J*T = pi/4 creates maximally entangled state (concurrence == 1)
    xx_hz = 2.5e5
    dur = 1.0 / (8.0 * xx_hz)
    xspec = TwoQubitHamiltonianSpec(xx_hz=xx_hz)
    u1 = evolve_unitary(xspec.build_drift(), xspec.build_drive_operator(), ControlPulseEnvelope("zero", dur), timesteps=16, check_convergence=False).unitary
    assert np.isclose(_concurrence(u1 @ psi0), 1.0, atol=1e-10)
