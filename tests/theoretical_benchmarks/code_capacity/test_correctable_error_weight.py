"""T66 — Distinguish detectable, correctable, and undetectable Pauli patterns (degeneracy)."""

import numpy as np

from architecture.code_model.code_validator import gf2_in_rowspace
from simulation.reference.code_model.code_registry import load_code_profile


def test_stabilizer_vs_logical_vs_correctable_d3() -> None:
    p = load_code_profile(3)
    # Single fault Z_4 is detectable (nonzero sX)
    e_single = np.zeros(9, dtype=np.uint8)
    e_single[4] = 1
    assert np.any((p.code.Hx @ e_single) % 2)

    # Stabilizer z0 = {0,1,3,4} gives zero sX syndrome and IS in rowspace(Hz)
    z0 = p.code.Hz[0]
    assert not np.any((p.code.Hx @ z0) % 2)
    assert gf2_in_rowspace(z0, p.code.Hz)

    # Logical Z_L = {0,1,2} gives zero sX syndrome and is NOT in rowspace(Hz)
    lz = p.code.logical_Z[0]
    assert not np.any((p.code.Hx @ lz) % 2)
    assert not gf2_in_rowspace(lz, p.code.Hz)

    # Aliased pair Z_4 Z_5 has exact same syndrome as Z_3 (syndrome degeneracy)
    e_3 = np.zeros(9, dtype=np.uint8); e_3[3] = 1
    e_45 = np.zeros(9, dtype=np.uint8); e_45[[4, 5]] = 1
    assert np.array_equal((p.code.Hx @ e_3) % 2, (p.code.Hx @ e_45) % 2)
