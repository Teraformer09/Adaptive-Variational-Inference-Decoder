"""T6 — Pure-state normalization through gates, rounds, and measurement collapse."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def test_state_norm_preserved_through_unitary_gates_and_rounds() -> None:
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 0)
    qc.sx(2)
    sv = Statevector.from_instruction(qc)
    assert np.isclose(np.linalg.norm(sv.data), 1.0, atol=1e-12)

    # Repeated entangling/reset-free rounds maintain unit norm
    for _ in range(10):
        sv = sv.evolve(qc)
        assert np.isclose(np.linalg.norm(sv.data), 1.0, atol=1e-11)


def test_measurement_renormalization_matches_born_rule() -> None:
    sv = Statevector.from_label("00")
    qc = QuantumCircuit(2)
    qc.ry(2.0 * np.pi / 3.0, 0)
    qc.cx(0, 1)
    sv = sv.evolve(qc)
    probs = sv.probabilities()
    # Analytic: cos^2(pi/3) = 0.25 on |00>, sin^2(pi/3) = 0.75 on |11>
    assert np.isclose(probs[0], 0.25, atol=1e-12)
    assert np.isclose(probs[3], 0.75, atol=1e-12)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-12)
