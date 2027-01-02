"""T9 — Stabilizer projector Hermiticity, idempotence, completeness & commuting eigenvalues."""

import numpy as np

I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def _projector(op: np.ndarray, outcome: int) -> np.ndarray:
    return 0.5 * (np.eye(op.shape[0], dtype=np.complex128) + ((-1) ** outcome) * op)


def test_stabilizer_projectors_exact_algebra() -> None:
    # 2-qubit commuting checks XX and ZZ
    s_x = np.kron(X2, X2)
    s_z = np.kron(Z2, Z2)
    assert np.allclose(s_x @ s_z, s_z @ s_x, atol=1e-12)

    p0 = _projector(s_x, 0)
    p1 = _projector(s_x, 1)
    assert np.allclose(p0, p0.conj().T, atol=1e-12)
    assert np.allclose(p0 @ p0, p0, atol=1e-12)
    assert np.allclose(p1 @ p1, p1, atol=1e-12)
    assert np.allclose(p0 @ p1, 0.0, atol=1e-12)
    assert np.allclose(p0 + p1, np.eye(4), atol=1e-12)

    # On |00>, Z⊗Z is deterministic (+1), X⊗X yields 50/50 projection
    ket00 = np.array([1, 0, 0, 0], dtype=np.complex128)
    assert np.isclose(np.real(ket00.conj() @ _projector(s_z, 0) @ ket00), 1.0, atol=1e-12)
    assert np.isclose(np.real(ket00.conj() @ p0 @ ket00), 0.5, atol=1e-12)
    assert np.isclose(np.real(ket00.conj() @ p1 @ ket00), 0.5, atol=1e-12)
