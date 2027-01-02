"""V4 Test — Logical state preparation spec & validation (d=3 and d=5)."""

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.quantum_state.logical_state_preparation import build_logical_preparation_spec
from simulation.reference.quantum_state.state_validation import validate_logical_state_and_extraction


def test_logical_state_prep_z_and_x_basis() -> None:
    for d in (3, 5):
        p = load_code_profile(d)
        s0 = build_logical_preparation_spec(p, logical_basis="Z", initial_logical_bit=0)
        assert s0.round0_x_checks_project is True and s0.logical_pauli_applied == "I"
        s1 = build_logical_preparation_spec(p, logical_basis="Z", initial_logical_bit=1)
        assert s1.logical_pauli_applied == "X_L" and len(s1.logical_support) == d
        assert validate_logical_state_and_extraction(p, logical_basis="Z", initial_logical_bit=0, rounds=2, shots=32)["all_passed"]
        assert validate_logical_state_and_extraction(p, logical_basis="X", initial_logical_bit=0, rounds=2, shots=32)["all_passed"]
