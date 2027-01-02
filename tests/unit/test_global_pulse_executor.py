"""V4.2 unit test: Small-system global pulse Hamiltonian executor."""

from __future__ import annotations

import numpy as np
import pytest

from simulation.stimulus.hardware.pulse.global_pulse_executor import execute_global_pulse_evolution


def test_global_pulse_executor_unitarity_and_zz_reference():
    t = 1.0e-6
    j_hz = 2.5e5
    res = execute_global_pulse_evolution(
        n_qubits=2,
        duration_s=t,
        timesteps=20,
        zz_couplings_hz=[(0, 1, j_hz)],
    )
    assert res.max_hermiticity_err < 1e-12
    assert res.unitarity_err < 1e-10
    # Analytic diagonal: exp(-i * 2*pi*j*t * diag(1,-1,-1,1))
    ang = 2.0 * np.pi * j_hz * t
    expected = np.diag(np.exp(-1j * ang * np.array([1.0, -1.0, -1.0, 1.0])))
    np.testing.assert_allclose(res.unitary, expected, atol=1e-9)

    with pytest.raises(ValueError, match="1 <= n_qubits <= 6"):
        execute_global_pulse_evolution(n_qubits=9, duration_s=1e-6)
