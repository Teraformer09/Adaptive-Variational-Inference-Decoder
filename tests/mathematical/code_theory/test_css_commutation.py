"""T1 — Exact GF(2) CSS commutation checks for rotated_surface_d3 and rotated_surface_d5."""

import numpy as np

from architecture.code_model.code_validator import offending_commutation_pairs
from simulation.reference.code_model.code_registry import load_code_profile


def _indep_even_overlap(supp_x, supp_z) -> bool:
    return (len(set(supp_x) & set(supp_z)) % 2) == 0


def test_css_commutation_exact_d3_and_d5() -> None:
    for d in (3, 5):
        p = load_code_profile(d)
        assert offending_commutation_pairs(p.code.Hx, p.code.Hz) == []
        for sx in p.code.x_check_supports:
            for sz in p.code.z_check_supports:
                assert _indep_even_overlap(sx, sz)


def test_css_commutation_detects_odd_overlap_pair() -> None:
    hx = np.array([[1, 1, 0]], dtype=np.uint8)
    hz = np.array([[1, 0, 1]], dtype=np.uint8)
    assert offending_commutation_pairs(hx, hz) == [(0, 0)]
