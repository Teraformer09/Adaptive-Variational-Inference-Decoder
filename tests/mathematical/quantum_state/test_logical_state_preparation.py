"""T8 — Logical state preparation in Z/X bases for d=3 and d=5."""

import pytest

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.quantum_state.logical_state_preparation import build_logical_preparation_spec
from simulation.reference.quantum_state.state_validation import validate_logical_state_and_extraction


def test_logical_state_prep_and_projection_d3_d5() -> None:
    for d in (3, 5):
        p = load_code_profile(d)
        for basis, bit in (("Z", 0), ("Z", 1), ("X", 0), ("X", 1)):
            spec = build_logical_preparation_spec(p, logical_basis=basis, initial_logical_bit=bit)
            assert spec.distance == d
            rep = validate_logical_state_and_extraction(p, logical_basis=basis, initial_logical_bit=bit, rounds=2, shots=32)
            assert rep["all_passed"] is True


def test_invalid_preparation_basis_rejected() -> None:
    with pytest.raises(ValueError):
        build_logical_preparation_spec(load_code_profile(3), logical_basis="Y")
