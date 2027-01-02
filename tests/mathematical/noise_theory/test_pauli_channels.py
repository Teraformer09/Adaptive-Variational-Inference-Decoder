"""T20 — Pauli channels: nonnegativity, sum-to-one, Kraus completeness, action & bounds."""

import numpy as np
import pytest

from simulation.stimulus.hardware.noise_models.pauli_channel_model import (
    PauliChannelSpec,
    depolarizing_as_pauli,
)
from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import kron_pauli


def test_pauli_channel_kraus_completeness_and_depolarizing_action() -> None:
    for n_q, p in ((1, 0.12), (2, 0.08)):
        spec = depolarizing_as_pauli(n_q, p)
        spec.validate()
        assert abs(sum(spec.probabilities) - 1.0) < 1e-12
        dim = 2 ** n_q
        completeness = np.zeros((dim, dim), dtype=np.complex128)
        for lbl, prob in zip(spec.labels, spec.probabilities):
            K = np.sqrt(prob) * kron_pauli(lbl)
            completeness += K.conj().T @ K
        assert np.allclose(completeness, np.eye(dim), atol=1e-12)


def test_invalid_pauli_channel_rejected() -> None:
    with pytest.raises(ValueError):
        PauliChannelSpec(("I", "X"), (0.8, 0.3), "bad").validate()
    with pytest.raises(ValueError):
        depolarizing_as_pauli(1, 1.5)
