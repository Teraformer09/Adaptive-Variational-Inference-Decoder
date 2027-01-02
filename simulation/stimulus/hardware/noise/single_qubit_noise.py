"""Location-Specific Single-Qubit Fault Model (AVID V4 — WP 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


VALID_LOCATIONS = ("gate_1q", "gate_2q_participant", "idle", "reset", "ancilla_prep", "readout")


@dataclass(frozen=True)
class SingleQubitLocationFault:
    qubit_index: int
    location: str
    px: float
    py: float
    pz: float
    round_index: int

    def validate(self) -> None:
        if self.location not in VALID_LOCATIONS:
            raise ValueError(f"Unsupported fault location '{self.location}'")
        total = self.px + self.py + self.pz
        if min(self.px, self.py, self.pz) < 0.0 or total > 1.0:
            raise ValueError(f"Invalid single-qubit Pauli probs ({self.px}, {self.py}, {self.pz})")

    def total_rate(self) -> float:
        return float(self.px + self.py + self.pz)
