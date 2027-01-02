"""T15 — Hamiltonian Hermiticity H(t) = H†(t) for drive, ZZ, XX, XZ & rejection of invalid H."""

import numpy as np
import pytest

from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import (
    TwoQubitHamiltonianSpec,
    assert_hermitian,
    hermiticity_error,
)


def test_combined_drive_and_crosstalk_hamiltonians_are_hermitian() -> None:
    spec = TwoQubitHamiltonianSpec(
        detuning_q0_hz=1.2e5,
        detuning_q1_hz=-0.8e5,
        drive_amp_q0_hz=5.0e6,
        drive_amp_q1_hz=3.0e6,
        zz_hz=2.5e5,
        xx_hz=4.0e4,
        xz_hz=2.0e4,
    )
    H = spec.build_drift() + spec.build_drive_operator()
    assert hermiticity_error(H) < 1e-12
    assert_hermitian(H)


def test_non_hermitian_hamiltonian_rejected() -> None:
    bad = np.array([[1.0, 1.0 + 1j], [0.0, 2.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match="not Hermitian"):
        assert_hermitian(bad, label="non_herm")
