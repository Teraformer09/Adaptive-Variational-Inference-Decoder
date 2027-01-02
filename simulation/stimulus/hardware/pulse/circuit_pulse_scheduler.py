"""Circuit-to-Pulse Timing Scheduler with Spectator & Overlap Detection (AVID V4.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Set, Tuple


@dataclass(frozen=True)
class ScheduledPulseOp:
    op_id: str
    gate_name: str
    qubits: Tuple[int, ...]
    start_s: float
    end_s: float
    round_index: int
    spectators: Tuple[int, ...]
    overlapping_op_ids: Tuple[str, ...]

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def build_circuit_pulse_schedule(
    operations: Iterable[Dict[str, object]],
    *,
    connectivity: Iterable[Tuple[int, int]] = (),
    reject_same_qubit_overlap: bool = True,
) -> List[ScheduledPulseOp]:
    """Build deterministic time-ordered pulse interaction schedule with overlaps & spectators."""
    adj: Dict[int, Set[int]] = {}
    for u, v in connectivity:
        ui, vi = int(u), int(v)
        adj.setdefault(ui, set()).add(vi)
        adj.setdefault(vi, set()).add(ui)

    raw_ops: List[Dict[str, object]] = []
    for idx, op in enumerate(operations):
        start = float(op["start_s"])
        dur = float(op["duration_s"])
        if start < 0.0 or dur < 0.0:
            raise ValueError(f"Negative timing in operation {op!r}")
        qubits = tuple(int(q) for q in op["qubits"])  # type: ignore[union-attr]
        raw_ops.append(
            {
                "op_id": str(op.get("op_id", f"op_{idx}")),
                "gate_name": str(op["gate_name"]),
                "qubits": qubits,
                "start_s": start,
                "end_s": start + dur,
                "round_index": int(op.get("round_index", 0)),
            }
        )

    raw_ops.sort(key=lambda d: (d["start_s"], d["end_s"], d["op_id"]))  # type: ignore[index]

    out: List[ScheduledPulseOp] = []
    for i, cur in enumerate(raw_ops):
        cur_q = set(cur["qubits"])  # type: ignore[arg-type]
        s_i, e_i = float(cur["start_s"]), float(cur["end_s"])
        overlaps: List[str] = []
        for j, oth in enumerate(raw_ops):
            if i == j:
                continue
            s_j, e_j = float(oth["start_s"]), float(oth["end_s"])
            if s_i < e_j and s_j < e_i:
                oth_q = set(oth["qubits"])  # type: ignore[arg-type]
                if reject_same_qubit_overlap and (cur_q & oth_q):
                    raise ValueError(
                        f"Schedule conflict: {cur['op_id']} and {oth['op_id']} overlap on qubits {sorted(cur_q & oth_q)}"
                    )
                overlaps.append(str(oth["op_id"]))

        specs: Set[int] = set()
        for q in cur_q:
            specs.update(adj.get(q, set()))
        specs.difference_update(cur_q)
        out.append(
            ScheduledPulseOp(
                op_id=str(cur["op_id"]),
                gate_name=str(cur["gate_name"]),
                qubits=cur["qubits"],  # type: ignore[arg-type]
                start_s=s_i,
                end_s=e_i,
                round_index=int(cur["round_index"]),
                spectators=tuple(sorted(specs)),
                overlapping_op_ids=tuple(sorted(overlaps)),
            )
        )
    return out
