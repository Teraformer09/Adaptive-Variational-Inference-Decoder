"""T3 — Logical operator commutation, anticommutation, and non-triviality (C13)."""

import numpy as np
import pytest

from architecture.code_model.code_validator import gf2_in_rowspace
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.reference.code_model.logical_operator_builder import build_logical_operators


def test_logical_operators_d3_and_d5() -> None:
    for d in (3, 5):
        p = load_code_profile(d)
        ops = build_logical_operators(p)
        assert len(ops.x_support) == d
        assert len(ops.z_support) == d
        assert np.all((p.code.Hz @ ops.x_vector) % 2 == 0)
        assert np.all((p.code.Hx @ ops.z_vector) % 2 == 0)
        assert int(np.dot(ops.x_vector, ops.z_vector) % 2) == 1
        assert not gf2_in_rowspace(ops.x_vector, p.code.Hx)
        assert not gf2_in_rowspace(ops.z_vector, p.code.Hz)


def test_logical_operator_rejects_trivial_or_commuting_pair() -> None:
    p = load_code_profile(3)
    # Replace logical_Z with X-stabilizer rowspace or commuting vector
    bad = type(p.code)(**{**p.code.__dict__, "logical_Z": p.code.Hz[:1].copy()})
    bad_prof = type(p)(**{**p.__dict__, "code": bad})
    with pytest.raises(ValueError):
        build_logical_operators(bad_prof)
