"""T55 — Integration: state preparation -> ideal stabilizer rounds -> logical preservation."""

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.quantum_state.state_validation import validate_logical_state_and_extraction


def test_state_to_stabilizer_d3_and_d5() -> None:
    for d in (3, 5):
        p = load_code_profile(d)
        for basis in ("Z", "X"):
            for bit in (0, 1):
                rep = validate_logical_state_and_extraction(p, logical_basis=basis, initial_logical_bit=bit, rounds=3, shots=32)
                assert rep["all_passed"] is True
                assert rep["deterministic_basis_stabilizers_plus1"] is True
                assert rep["repeated_rounds_consistent"] is True
