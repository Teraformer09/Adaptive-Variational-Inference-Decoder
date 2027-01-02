"""T10 — Gate unitarity U†U = I for single/two-qubit gates and compositions."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def test_standard_and_composed_gates_are_unitary() -> None:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.sx(1)
    qc.rz(0.73, 0)
    qc.cx(0, 1)
    qc.cz(1, 0)
    U = Operator(qc).data
    assert np.allclose(U.conj().T @ U, np.eye(4), atol=1e-12)
    assert np.allclose(U @ U.conj().T, np.eye(4), atol=1e-12)


def test_non_unitary_matrix_detected() -> None:
    bad = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.complex128)
    assert not np.allclose(bad.conj().T @ bad, np.eye(2), atol=1e-6)
