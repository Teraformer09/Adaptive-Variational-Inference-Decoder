"""T11 — Pauli commutation, cross-qubit commutation & logical anticommutation."""

import numpy as np

I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def test_pauli_commutators_and_anticommutators() -> None:
    assert np.allclose(X2 @ Z2 + Z2 @ X2, 0.0, atol=1e-12)
    assert np.allclose(X2 @ Y2 - Y2 @ X2, 2j * Z2, atol=1e-12)
    assert np.allclose(np.kron(X2, I2) @ np.kron(I2, Z2), np.kron(I2, Z2) @ np.kron(X2, I2), atol=1e-12)
    # Weight-2 ZZ commutes with XX
    assert np.allclose(np.kron(X2, X2) @ np.kron(Z2, Z2), np.kron(Z2, Z2) @ np.kron(X2, X2), atol=1e-12)
