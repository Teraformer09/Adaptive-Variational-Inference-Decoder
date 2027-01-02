"""
Immutable Hardware Calibration Snapshot (Layer 1 — WP 1.2).

Enforces `architecture/contracts/hardware_calibration_v1.yaml` with canonical
SHA-256 hashing and explicit tracking of unknown/missing provider properties.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, Optional, Tuple


def compute_snapshot_hash(payload: Dict[str, Any]) -> str:
    canonical = {k: v for k, v in payload.items() if k != "snapshot_hash"}
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class QubitCalibration:
    qubit_index: int
    t1_s: Optional[float]
    t2_s: Optional[float]
    frequency_hz: Optional[float]
    readout_assignment_matrix: Optional[Tuple[Tuple[float, float], Tuple[float, float]]]
    readout_error: Optional[float]
    unknown_fields: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qubit_index": self.qubit_index,
            "t1_s": self.t1_s,
            "t2_s": self.t2_s,
            "frequency_hz": self.frequency_hz,
            "readout_assignment_matrix": (
                [list(r) for r in self.readout_assignment_matrix]
                if self.readout_assignment_matrix is not None
                else None
            ),
            "readout_error": self.readout_error,
            "unknown_fields": list(self.unknown_fields),
        }


@dataclass(frozen=True)
class GateCalibration:
    gate: str
    qubits: Tuple[int, ...]
    error_rate: Optional[float]
    duration_s: Optional[float]
    provenance: str = "calibration_snapshot"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gate": self.gate,
            "qubits": list(self.qubits),
            "error_rate": self.error_rate,
            "duration_s": self.duration_s,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class CouplingEdge:
    control: int
    target: int
    gate_name: str
    duration_s: Optional[float]
    error_rate: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "control": self.control,
            "target": self.target,
            "gate_name": self.gate_name,
            "duration_s": self.duration_s,
            "error_rate": self.error_rate,
        }


@dataclass(frozen=True)
class HardwareCalibration:
    schema_version: str
    backend_name: str
    backend_version: str
    source_type: str
    captured_at_utc: str
    n_qubits: int
    basis_gates: Tuple[str, ...]
    qubits: Tuple[QubitCalibration, ...]
    gate_properties: Tuple[GateCalibration, ...]
    coupling_edges: Tuple[CouplingEdge, ...]
    unknown_fields: Tuple[str, ...]
    snapshot_hash: str

    def qubit_by_index(self, idx: int) -> QubitCalibration:
        for q in self.qubits:
            if q.qubit_index == idx:
                return q
        raise KeyError(f"Qubit {idx} not present in calibration snapshot '{self.backend_name}'")

    def gate_lookup(self) -> Dict[Tuple[str, Tuple[int, ...]], GateCalibration]:
        return {(g.gate.lower(), g.qubits): g for g in self.gate_properties}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "backend_name": self.backend_name,
            "backend_version": self.backend_version,
            "source_type": self.source_type,
            "captured_at_utc": self.captured_at_utc,
            "n_qubits": self.n_qubits,
            "basis_gates": list(self.basis_gates),
            "qubits": [q.to_dict() for q in self.qubits],
            "gate_properties": [g.to_dict() for g in self.gate_properties],
            "coupling_edges": [e.to_dict() for e in self.coupling_edges],
            "unknown_fields": list(self.unknown_fields),
            "snapshot_hash": self.snapshot_hash,
        }
