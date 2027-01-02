"""Pulse Interface & Control Trace Record Contract (AVID V4 — pulse_trace_v1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class PulseOperationRecord:
    operation_id: str
    seq_id: int
    round_index: int
    circuit_version: str
    qubits: Tuple[int, ...]
    channel_id: str
    gate_name: str
    t_start_s: float
    t_end_s: float
    duration_s: float
    waveform_type: str
    commanded_params: Dict[str, float]
    delivered_params: Dict[str, float]
    concurrent_ops: Tuple[str, ...] = ()
    signal_quality: float = 1.0
    valid: bool = True
    missing_fields: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "seq_id": self.seq_id,
            "round_index": self.round_index,
            "circuit_version": self.circuit_version,
            "qubits": list(self.qubits),
            "channel_id": self.channel_id,
            "gate_name": self.gate_name,
            "t_start_s": self.t_start_s,
            "t_end_s": self.t_end_s,
            "duration_s": self.duration_s,
            "waveform_type": self.waveform_type,
            "commanded_params": dict(self.commanded_params),
            "delivered_params": dict(self.delivered_params),
            "concurrent_ops": list(self.concurrent_ops),
            "signal_quality": self.signal_quality,
            "valid": self.valid,
            "missing_fields": list(self.missing_fields),
        }


@dataclass(frozen=True)
class ScheduledPulseSchedule:
    circuit_version: str
    operations: Tuple[PulseOperationRecord, ...]
    total_duration_s: float
    edge_overlap_counts: Dict[Tuple[int, int], int] = field(default_factory=dict)
