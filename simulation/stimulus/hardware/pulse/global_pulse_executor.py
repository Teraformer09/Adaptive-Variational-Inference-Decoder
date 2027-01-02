"""Small-System Global Pulse Hamiltonian Executor (AVID V4.2).

Embeds single-qubit drives and simultaneous ZZ/XX/XZ pair couplings into the
full 2^n Hilbert space for small reference systems (enforces n_qubits <= 6 so
dense 25-qubit d=5 simulation is never attempted by accident).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
from scipy.linalg import expm

_I = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _embed_1q(op: np.ndarray, q: int, n_qubits: int) -> np.ndarray:
    res = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for i in range(n_qubits):
        res = np.kron(res, op if i == q else _I)
    return res


def _embed_2q(op_a: np.ndarray, qa: int, op_b: np.ndarray, qb: int, n_qubits: int) -> np.ndarray:
    res = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for i in range(n_qubits):
        if i == qa:
            res = np.kron(res, op_a)
        elif i == qb:
            res = np.kron(res, op_b)
        else:
            res = np.kron(res, _I)
    return res


@dataclass(frozen=True)
class GlobalPulseResult:
    n_qubits: int
    duration_s: float
    timesteps: int
    unitary: np.ndarray
    max_hermiticity_err: float
    unitarity_err: float
    active_interactions: Tuple[Tuple[str, Tuple[int, int], float], ...]
    checksum: str


def execute_global_pulse_evolution(
    *,
    n_qubits: int,
    duration_s: float,
    timesteps: int = 24,
    drives_x_hz: Dict[int, float] | None = None,
    zz_couplings_hz: Iterable[Tuple[int, int, float]] = (),
    xx_couplings_hz: Iterable[Tuple[int, int, float]] = (),
    xz_couplings_hz: Iterable[Tuple[int, int, float]] = (),
) -> GlobalPulseResult:
    if n_qubits < 1 or n_qubits > 6:
        raise ValueError(f"Global dense pulse executor restricted to 1 <= n_qubits <= 6 (got {n_qubits})")
    if duration_s < 0.0 or not np.isfinite(duration_s):
        raise ValueError(f"duration_s must be finite and >= 0, got {duration_s!r}")
    if timesteps < 1:
        raise ValueError(f"timesteps must be >= 1, got {timesteps}")

    dim = 1 << n_qubits
    H = np.zeros((dim, dim), dtype=np.complex128)
    active = []

    if drives_x_hz:
        for q, hz in sorted(drives_x_hz.items()):
            if not (0 <= int(q) < n_qubits):
                raise ValueError(f"Drive qubit {q} out of range for n_qubits={n_qubits}")
            H += (2.0 * np.pi * float(hz)) * _embed_1q(_X, int(q), n_qubits)

    for label, op_a, op_b, entries in (
        ("ZZ", _Z, _Z, zz_couplings_hz),
        ("XX", _X, _X, xx_couplings_hz),
        ("XZ", _X, _Z, xz_couplings_hz),
    ):
        for u, v, hz in entries:
            ui, vi = int(u), int(v)
            if ui == vi or not (0 <= ui < n_qubits) or not (0 <= vi < n_qubits):
                raise ValueError(f"Invalid {label} pair ({ui}, {vi}) for n_qubits={n_qubits}")
            hf = float(hz)
            if not np.isfinite(hf):
                raise ValueError(f"Non-finite {label} coupling {hz!r}")
            H += (2.0 * np.pi * hf) * _embed_2q(op_a, ui, op_b, vi, n_qubits)
            active.append((label, (min(ui, vi), max(ui, vi)), hf))

    herm_err = float(np.max(np.abs(H - H.conj().T)))
    if herm_err > 1e-9:
        raise RuntimeError(f"Non-Hermitian global Hamiltonian detected: max_err={herm_err}")

    dt = float(duration_s) / float(timesteps)
    step_u = expm(-1j * H * dt)
    U = np.eye(dim, dtype=np.complex128)
    for _ in range(timesteps):
        U = step_u @ U

    unit_err = float(np.max(np.abs(U.conj().T @ U - np.eye(dim, dtype=np.complex128))))
    raw = json.dumps(
        {
            "n_qubits": n_qubits,
            "duration_s": float(duration_s),
            "timesteps": int(timesteps),
            "active": [[a, list(p), h] for a, p, h in active],
            "U_real_round": np.round(U.real, 10).tolist(),
            "U_imag_round": np.round(U.imag, 10).tolist(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return GlobalPulseResult(
        n_qubits=n_qubits,
        duration_s=float(duration_s),
        timesteps=int(timesteps),
        unitary=U,
        max_hermiticity_err=herm_err,
        unitarity_err=unit_err,
        active_interactions=tuple(active),
        checksum=hashlib.sha256(raw).hexdigest(),
    )
