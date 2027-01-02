"""T12 — CNOT Pauli conjugation rules (X-control, Z-target, Y) via direct matrix evolution."""

import numpy as np

I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
# Control = MSB (qubit 0 in kron order), Target = LSB (qubit 1)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)


def test_cnot_pauli_propagation_exact() -> None:
    # X I -> X X
    assert np.allclose(CNOT @ np.kron(X2, I2) @ CNOT, np.kron(X2, X2), atol=1e-12)
    # I Z -> Z Z
    assert np.allclose(CNOT @ np.kron(I2, Z2) @ CNOT, np.kron(Z2, Z2), atol=1e-12)
    # I X -> I X, Z I -> Z I
    assert np.allclose(CNOT @ np.kron(I2, X2) @ CNOT, np.kron(I2, X2), atol=1e-12)
    assert np.allclose(CNOT @ np.kron(Z2, I2) @ CNOT, np.kron(Z2, I2), atol=1e-12)
    # Y I -> Y X
    assert np.allclose(CNOT @ np.kron(Y2, I2) @ CNOT, np.kron(Y2, X2), atol=1e-12)
