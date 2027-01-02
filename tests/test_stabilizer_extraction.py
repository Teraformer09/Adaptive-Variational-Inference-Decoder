"""V4 Test — Stabilizer extraction & repeated-round consistency."""

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.quantum_state.state_validation import validate_logical_state_and_extraction


def test_stabilizer_extraction_preserves_logical_one() -> None:
    for d in (3, 5):
        p = load_code_profile(d)
        rep = validate_logical_state_and_extraction(p, logical_basis="Z", initial_logical_bit=1, rounds=3, shots=32)
        assert rep["all_passed"] is True
        assert rep["logical_eigenvalue_preserved"] is True
