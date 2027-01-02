"""Control Channel Mapper (AVID V4)."""

from __future__ import annotations

from typing import Sequence


def map_operation_to_channel(gate_name: str, qubits: Sequence[int]) -> str:
    g = gate_name.lower()
    qs = [int(q) for q in qubits]
    if g == "measure":
        return f"meas_q{qs[0]}"
    if g == "reset":
        return f"reset_q{qs[0]}"
    if len(qs) == 2:
        return f"cr_q{qs[0]}_q{qs[1]}"
    if len(qs) == 1:
        return f"drive_q{qs[0]}"
    return f"aux_{g}"
