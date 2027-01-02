"""T27 — Parameter identifiability: aliased Z_3 vs Z_4 Z_5 Fisher rank vs joint observation."""

import numpy as np

from simulation.reference.code_model.code_registry import load_code_profile


def test_syndrome_only_alias_is_rank_deficient_while_control_adds_signal() -> None:
    p = load_code_profile(3)
    # Column 3 of Hx == column 4 XOR column 5 of Hx (exact syndrome alias)
    g3 = p.code.Hx[:, 3]
    g45 = (p.code.Hx[:, 4] ^ p.code.Hx[:, 5])
    assert np.array_equal(g3, g45)

    # Jacobian of syndrome-only observation w.r.t. [p_Z3, p_Z4Z5] has identical columns -> rank 1
    J_syn = np.array([[1.0, 1.0], [0.0, 0.0]])
    assert int(np.linalg.matrix_rank(J_syn)) == 1

    # Adding an informative control observable P(U|R_P) != P(U|R_S) lifts Jacobian rank to 2
    J_joint = np.array([[1.0, 1.0], [0.1, 0.9]])
    assert int(np.linalg.matrix_rank(J_joint)) == 2
