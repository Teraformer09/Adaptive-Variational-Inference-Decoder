"""
Logical State Preparation Specification (AVID V4).

Distinguishes the initial product state (|0>^n or |+>^n) from the stabilizer-
projected logical eigenstate obtained after the first round of check readout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from simulation.reference.code_model.code_registry import CodeProfile
from simulation.reference.code_model.logical_operator_builder import build_logical_operators


@dataclass(frozen=True)
class LogicalPreparationSpec:
    profile_id: str
    distance: int
    n_data: int
    logical_basis: str            # "Z" or "X"
    initial_logical_bit: int      # 0 or 1
    single_qubit_init: str        # "|0>" or "|+>"
    logical_pauli_applied: str    # "I", "X_L", or "Z_L"
    logical_support: Tuple[int, ...]
    round0_x_checks_project: bool
    round0_z_checks_project: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "distance": self.distance,
            "n_data": self.n_data,
            "logical_basis": self.logical_basis,
            "initial_logical_bit": self.initial_logical_bit,
            "single_qubit_init": self.single_qubit_init,
            "logical_pauli_applied": self.logical_pauli_applied,
            "logical_support": list(self.logical_support),
            "round0_x_checks_project": self.round0_x_checks_project,
            "round0_z_checks_project": self.round0_z_checks_project,
        }


def build_logical_preparation_spec(
    profile: CodeProfile,
    *,
    logical_basis: str = "Z",
    initial_logical_bit: int = 0,
) -> LogicalPreparationSpec:
    basis = logical_basis.upper()
    if basis not in ("X", "Z"):
        raise ValueError(f"Unsupported logical_basis '{logical_basis}'")
    if initial_logical_bit not in (0, 1):
        raise ValueError(f"initial_logical_bit must be 0 or 1, got {initial_logical_bit}")
    ops = build_logical_operators(profile)
    if basis == "Z":
        return LogicalPreparationSpec(
            profile_id=profile.profile_id,
            distance=profile.distance,
            n_data=profile.n_data,
            logical_basis="Z",
            initial_logical_bit=initial_logical_bit,
            single_qubit_init="|0>",
            logical_pauli_applied="X_L" if initial_logical_bit == 1 else "I",
            logical_support=ops.x_support if initial_logical_bit == 1 else (),
            round0_x_checks_project=True,
            round0_z_checks_project=False,
        )
    return LogicalPreparationSpec(
        profile_id=profile.profile_id,
        distance=profile.distance,
        n_data=profile.n_data,
        logical_basis="X",
        initial_logical_bit=initial_logical_bit,
        single_qubit_init="|+>",
        logical_pauli_applied="Z_L" if initial_logical_bit == 1 else "I",
        logical_support=ops.z_support if initial_logical_bit == 1 else (),
        round0_x_checks_project=False,
        round0_z_checks_project=True,
    )
