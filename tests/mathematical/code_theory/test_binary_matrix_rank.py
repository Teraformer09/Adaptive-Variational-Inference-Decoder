"""T2 — Exact GF(2) binary matrix rank (never floating-point rank)."""

import numpy as np
import pytest

from architecture.code_model.code_validator import gf2_rank
from simulation.reference.code_model.code_registry import load_code_profile


def test_d3_and_d5_ranks_and_k() -> None:
    for d, exp_r in ((3, 4), (5, 12)):
        p = load_code_profile(d)
        rx = gf2_rank(p.code.Hx)
        rz = gf2_rank(p.code.Hz)
        assert rx == exp_r and rz == exp_r
        assert p.n_data - rx - rz == 1


def test_gf2_rank_differs_from_real_rank_on_dependent_rows() -> None:
    # Real rank is 3, GF(2) rank is 2 because r0 + r1 + r2 = 0 (mod 2)
    mat = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.uint8)
    assert gf2_rank(mat) == 2
    assert int(np.linalg.matrix_rank(mat.astype(float))) == 3


def test_gf2_rank_rejects_non_2d() -> None:
    with pytest.raises(ValueError, match="2D"):
        gf2_rank(np.array([1, 0, 1], dtype=np.uint8))
