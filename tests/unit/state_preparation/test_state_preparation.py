"""T40 — Unit tests for logical_state_preparation, state_preparation & state_validation."""

import pytest

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.quantum_state.logical_state_preparation import build_logical_preparation_spec
from simulation.reference.quantum_state.state_validation import validate_logical_state_and_extraction
from simulation.stimulus.hardware.circuits.state_preparation import append_state_preparation
from qiskit import QuantumCircuit, QuantumRegister


def test_state_preparation_spec_and_circuit_gates() -> None:
    p = load_code_profile(3)
    spec = build_logical_preparation_spec(p, logical_basis="Z", initial_logical_bit=1)
    assert spec.logical_pauli_applied == "X_L"
    qreg = QuantumRegister(9, "data")
    qc = QuantumCircuit(qreg)
    append_state_preparation(qc, qreg, p, logical_basis="Z", initial_logical_bit=1)
    assert dict(qc.count_ops())["x"] == 3
    assert validate_logical_state_and_extraction(p, logical_basis="Z", initial_logical_bit=1, rounds=2, shots=32)["all_passed"]


def test_state_preparation_rejects_invalid_bit() -> None:
    with pytest.raises(ValueError):
        build_logical_preparation_spec(load_code_profile(3), initial_logical_bit=2)
