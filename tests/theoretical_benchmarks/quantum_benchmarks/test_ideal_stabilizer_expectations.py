"""T68 — Theoretical benchmark: ideal stabilizer expectations match analytic +1 / projection."""

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.quantum_state.state_validation import validate_logical_state_and_extraction


def test_ideal_stabilizer_expectations_analytic() -> None:
    p = load_code_profile(3)
    rep = validate_logical_state_and_extraction(p, logical_basis="Z", initial_logical_bit=0, rounds=4, shots=64)
    assert rep["deterministic_basis_stabilizers_plus1"] is True
    assert rep["repeated_rounds_consistent"] is True
    assert rep["logical_eigenvalue_preserved"] is True
