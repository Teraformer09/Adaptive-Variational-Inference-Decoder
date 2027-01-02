"""
Canonical Logical Operator Builder (AVID V4).

Reads logical X_L / Z_L supports strictly from a validated `CodeProfile`,
verifies commutation with all stabilizers and mutual anticommutation, and
exposes mask/application helpers shared across state prep and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister

from simulation.reference.code_model.code_registry import CodeProfile
from simulation.reference.code_model.code_validator import gf2_in_rowspace


@dataclass(frozen=True)
class LogicalOperatorPair:
    profile_id: str
    distance: int
    x_support: Tuple[int, ...]
    z_support: Tuple[int, ...]
    x_vector: np.ndarray
    z_vector: np.ndarray

    def to_dict(self) -> Dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "distance": self.distance,
            "x_support": list(self.x_support),
            "z_support": list(self.z_support),
            "x_weight": int(len(self.x_support)),
            "z_weight": int(len(self.z_support)),
        }


def build_logical_operators(profile: CodeProfile) -> LogicalOperatorPair:
    hx = np.asarray(profile.code.Hx, dtype=np.uint8)
    hz = np.asarray(profile.code.Hz, dtype=np.uint8)
    lx = np.asarray(profile.code.logical_X[0], dtype=np.uint8)
    lz = np.asarray(profile.code.logical_Z[0], dtype=np.uint8)

    if not np.all((hz @ lx) % 2 == 0):
        raise ValueError(f"Logical X does not commute with Hz for {profile.profile_id}")
    if not np.all((hx @ lz) % 2 == 0):
        raise ValueError(f"Logical Z does not commute with Hx for {profile.profile_id}")
    if int(np.dot(lx, lz) % 2) != 1:
        raise ValueError(f"Logical X and Z do not anticommute for {profile.profile_id}")
    if gf2_in_rowspace(lx, hx) or gf2_in_rowspace(lz, hz):
        raise ValueError(f"Trivial logical operator detected for {profile.profile_id}")

    return LogicalOperatorPair(
        profile_id=profile.profile_id,
        distance=profile.distance,
        x_support=tuple(int(i) for i in np.flatnonzero(lx)),
        z_support=tuple(int(i) for i in np.flatnonzero(lz)),
        x_vector=lx.copy(),
        z_vector=lz.copy(),
    )


def apply_logical_pauli(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    ops: LogicalOperatorPair,
    pauli: str,
) -> None:
    p = pauli.upper()
    if p == "X":
        for q in ops.x_support:
            qc.x(data_reg[q])
    elif p == "Z":
        for q in ops.z_support:
            qc.z(data_reg[q])
    else:
        raise ValueError(f"Unsupported logical Pauli '{pauli}'; expected 'X' or 'Z'")
