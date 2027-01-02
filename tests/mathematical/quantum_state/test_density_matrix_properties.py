"""T7 — Density-matrix trace, Hermiticity, PSD, partial trace & nonphysical rejection."""

import numpy as np
from qiskit.quantum_info import DensityMatrix, partial_trace


def _is_physical_dm(rho: np.ndarray, tol: float = 1e-10) -> bool:
    herm = np.allclose(rho, rho.conj().T, atol=tol)
    tr1 = abs(np.trace(rho) - 1.0) < tol
    eigs = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    psd = bool(np.all(eigs >= -tol))
    return bool(herm and tr1 and psd)


def test_pure_bell_mixed_and_partial_trace_density_matrices() -> None:
    bell = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2.0)
    rho = np.outer(bell, bell.conj())
    assert _is_physical_dm(rho)
    dm = DensityMatrix(rho)
    red = partial_trace(dm, [1]).data
    assert _is_physical_dm(red)
    assert np.allclose(red, 0.5 * np.eye(2), atol=1e-12)


def test_nonphysical_density_matrix_detected() -> None:
    bad_eig = np.diag([1.2, -0.2]).astype(np.complex128)
    assert not _is_physical_dm(bad_eig)
    bad_trace = np.diag([0.4, 0.4]).astype(np.complex128)
    assert not _is_physical_dm(bad_trace)
