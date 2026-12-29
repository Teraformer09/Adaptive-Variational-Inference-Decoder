"""
Circuit Interface & Spec Contract (Layer 1 — WP 1.4).

Defines immutable circuit specifications and register metadata shared by
d=3 and d=5 rotated surface-code circuit builders, transpilers, and executors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class RegisterLayout:
    """Explicit classical/quantum register layout (never inferred from string slicing)."""

    data_register: str
    data_qubits: Tuple[int, ...]
    x_ancilla_register: str
    x_ancilla_qubits: Tuple[int, ...]
    z_ancilla_register: str
    z_ancilla_qubits: Tuple[int, ...]
    x_round_registers: Tuple[str, ...]
    z_round_registers: Tuple[str, ...]
    final_data_register: str
    ancilla_strategy: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "data_register": self.data_register,
            "data_qubits": list(self.data_qubits),
            "x_ancilla_register": self.x_ancilla_register,
            "x_ancilla_qubits": list(self.x_ancilla_qubits),
            "z_ancilla_register": self.z_ancilla_register,
            "z_ancilla_qubits": list(self.z_ancilla_qubits),
            "x_round_registers": list(self.x_round_registers),
            "z_round_registers": list(self.z_round_registers),
            "final_data_register": self.final_data_register,
            "ancilla_strategy": self.ancilla_strategy,
        }


@dataclass(frozen=True)
class SurfaceCodeCircuitSpec:
    profile_id: str
    distance: int
    rounds: int
    logical_basis: str          # "Z" (|0_L>) or "X" (|+_L>)
    initial_logical_bit: int    # 0 or 1
    ancilla_strategy: str       # "one_per_check" (naive) or "reused_basis"
    include_final_data_measurement: bool = True
    injected_faults: Tuple[Tuple[int, str, int], ...] = ()  # (round_idx, pauli 'X'|'Z'|'Y', data_idx)

    def validate(self) -> None:
        if self.rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {self.rounds}")
        if self.logical_basis.upper() not in ("X", "Z"):
            raise ValueError(f"logical_basis must be 'X' or 'Z', got {self.logical_basis}")
        if self.initial_logical_bit not in (0, 1):
            raise ValueError(f"initial_logical_bit must be 0 or 1, got {self.initial_logical_bit}")
        if self.ancilla_strategy not in ("one_per_check", "reused_basis"):
            raise ValueError(f"Unsupported ancilla_strategy '{self.ancilla_strategy}'")
        for r_idx, pauli, q_idx in self.injected_faults:
            if not (0 <= r_idx < self.rounds):
                raise ValueError(f"Fault round index {r_idx} out of range [0, {self.rounds})")
            if pauli.upper() not in ("X", "Y", "Z"):
                raise ValueError(f"Unsupported fault Pauli '{pauli}'")
            if q_idx < 0:
                raise ValueError(f"Invalid data qubit index {q_idx}")
