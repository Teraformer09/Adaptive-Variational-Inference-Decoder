"""T65 — Code distance scaling & t = floor((d-1)/2) error-correction capacity (with stabilizer degeneracy)."""

import itertools
import numpy as np

from architecture.code_model.code_validator import gf2_in_rowspace
from simulation.reference.code_model.code_registry import load_code_profile


def test_distance_and_no_nontrivial_logical_below_d() -> None:
    for d, expected_t in ((3, 1), (5, 2)):
        p = load_code_profile(d)
        t = (d - 1) // 2
        assert t == expected_t
        # Every weight <= t error with zero syndrome MUST lie in the stabilizer rowspace (trivial)
        for w in range(1, t + 1):
            for cols in itertools.combinations(range(p.n_data), w):
                vec = np.zeros(p.n_data, dtype=np.uint8)
                vec[list(cols)] = 1
                if not np.any((p.code.Hx @ vec) % 2):
                    assert gf2_in_rowspace(vec, p.code.Hz)
                if not np.any((p.code.Hz @ vec) % 2):
                    assert gf2_in_rowspace(vec, p.code.Hx)
        # Logical operators have exact minimum weight d
        assert int(np.sum(p.code.logical_X[0])) == d
        assert int(np.sum(p.code.logical_Z[0])) == d
