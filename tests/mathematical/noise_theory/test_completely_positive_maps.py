"""T21 — CPTP maps: Choi matrix Hermiticity, positivity, trace preservation & non-CP detection."""

import numpy as np
from qiskit.quantum_info import Choi, Kraus, SuperOp


def test_pauli_kraus_choi_is_cptp() -> None:
    p = 0.15
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    I = np.eye(2, dtype=np.complex128)
    kraus = Kraus([np.sqrt(1 - p) * I, np.sqrt(p) * X])
    assert kraus.is_cp()
    assert kraus.is_tp()
    choi = Choi(kraus).data
    assert np.allclose(choi, choi.conj().T, atol=1e-12)
    eigs = np.linalg.eigvalsh(choi)
    assert np.all(eigs >= -1e-12)


def test_transpose_map_is_not_completely_positive() -> None:
    # Transpose superoperator is positive but NOT completely positive (negative Choi eigenvalue)
    choi_t = Choi(SuperOp(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)))
    eigs = np.linalg.eigvalsh(choi_t.data)
    assert np.min(eigs) < -0.5
