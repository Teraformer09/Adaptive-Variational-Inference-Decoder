"""V4.2 system test (§19.6): Isolated ZZ, XX, XZ & mixed crosstalk matrix."""

from __future__ import annotations

import numpy as np

from simulation.stimulus.hardware.pulse.global_pulse_executor import execute_global_pulse_evolution
from simulation.stimulus.hardware.pulse_physics.coherent_error_model import pauli_twirl_channel_2q


def test_crosstalk_regime_matrix_zz_xx_xz_and_mixed():
    cases = [
        ("ZZ", [(0, 1, 2e5)], [], []),
        ("XX", [], [(0, 1, 1e5)], []),
        ("XZ", [], [], [(0, 1, 1e5)]),
        ("MIXED", [(0, 1, 1.5e5)], [(0, 1, 5e4)], [(0, 1, 4e4)]),
    ]
    for name, zz, xx, xz in cases:
        res = execute_global_pulse_evolution(
            n_qubits=2, duration_s=5e-7, timesteps=12,
            zz_couplings_hz=zz, xx_couplings_hz=xx, xz_couplings_hz=xz,
        )
        assert res.unitarity_err < 1e-10, name
        labels, probs = pauli_twirl_channel_2q(res.unitary)
        assert np.isclose(np.sum(probs), 1.0, atol=1e-9), name
        non_id = sum(float(p) for l, p in zip(labels, probs) if l != "II")
        assert non_id > 0.0, f"{name} produced trivial identity channel"
