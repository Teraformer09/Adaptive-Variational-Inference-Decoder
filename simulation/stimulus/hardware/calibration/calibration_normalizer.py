"""
Calibration Normalizer & Schema Validator (Layer 1 — WP 1.2).

Validates units, bounds, readout stochasticity, absence of secrets, and explicit
tracking of unknown/missing properties before freezing a `HardwareCalibration`.
"""

from __future__ import annotations

from typing import Any, Dict, List

from simulation.stimulus.hardware.calibration.calibration_snapshot import (
    GateCalibration,
    HardwareCalibration,
    QubitCalibration,
    compute_snapshot_hash,
)
from simulation.stimulus.hardware.calibration.gate_duration_extractor import extract_gate_duration_s
from simulation.stimulus.hardware.calibration.gate_error_extractor import extract_gate_error
from simulation.stimulus.hardware.calibration.readout_error_extractor import extract_readout_matrix
from simulation.stimulus.hardware.calibration.topology_extractor import extract_coupling_edges

_SECRET_SUBSTRINGS = ("token", "api_key", "secret", "password", "credential")
_ROW_SUM_TOL = 1.0e-9


def _check_no_secrets(raw: Dict[str, Any]) -> None:
    for k in raw:
        lk = str(k).lower()
        if any(s in lk for s in _SECRET_SUBSTRINGS):
            raise ValueError(f"Secret-like key '{k}' is forbidden in calibration snapshots")


def _check_prob(val: float | None, label: str) -> None:
    if val is None:
        return
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"Probability out of bounds for {label}: {val}")


def _check_positive_optional(val: float | None, label: str) -> None:
    if val is None:
        return
    if val <= 0.0:
        raise ValueError(f"Expected strictly positive value for {label}, got {val}")


def normalize_calibration(raw: Dict[str, Any]) -> HardwareCalibration:
    _check_no_secrets(raw)
    required = ("backend_name", "backend_version", "source_type", "captured_at_utc", "n_qubits", "basis_gates", "qubits")
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"Calibration snapshot missing required fields: {missing}")

    n_qubits = int(raw["n_qubits"])
    if n_qubits <= 0:
        raise ValueError(f"n_qubits must be > 0, got {n_qubits}")

    unknown_fields: List[str] = list(raw.get("unknown_fields", []))
    norm_qubits: List[QubitCalibration] = []
    for rq in raw["qubits"]:
        qi = int(rq["qubit_index"])
        if not (0 <= qi < n_qubits):
            raise ValueError(f"qubit_index {qi} out of range [0, {n_qubits})")
        t1 = float(rq["t1_s"]) if rq.get("t1_s") is not None else None
        t2 = float(rq["t2_s"]) if rq.get("t2_s") is not None else None
        freq = float(rq["frequency_hz"]) if rq.get("frequency_hz") is not None else None
        _check_positive_optional(t1, f"q{qi}.t1_s")
        _check_positive_optional(t2, f"q{qi}.t2_s")
        _check_positive_optional(freq, f"q{qi}.frequency_hz")

        rmat, rerr = extract_readout_matrix(rq)
        if rmat is not None:
            for r_i, row in enumerate(rmat):
                for p in row:
                    _check_prob(p, f"q{qi}.readout_matrix[{r_i}]")
                if abs(sum(row) - 1.0) > _ROW_SUM_TOL:
                    raise ValueError(f"q{qi} readout matrix row {r_i} sums to {sum(row)} != 1.0")
        _check_prob(rerr, f"q{qi}.readout_error")

        q_unknown: List[str] = []
        if t1 is None:
            q_unknown.append("t1_s")
        if t2 is None:
            q_unknown.append("t2_s")
        if freq is None:
            q_unknown.append("frequency_hz")
        if rmat is None:
            q_unknown.append("readout_assignment_matrix")
        for uf in q_unknown:
            unknown_fields.append(f"qubit_{qi}.{uf}")

        norm_qubits.append(
            QubitCalibration(
                qubit_index=qi,
                t1_s=t1,
                t2_s=t2,
                frequency_hz=freq,
                readout_assignment_matrix=rmat,
                readout_error=rerr,
                unknown_fields=tuple(q_unknown),
            )
        )

    norm_gates: List[GateCalibration] = []
    for rg in raw.get("gate_properties", []):
        gname = str(rg["gate"]).lower()
        qtuple = tuple(int(q) for q in rg["qubits"])
        err = extract_gate_error(rg)
        dur = extract_gate_duration_s(rg)
        _check_prob(err, f"gate {gname}{qtuple}.error_rate")
        _check_positive_optional(dur, f"gate {gname}{qtuple}.duration_s")
        if err is None:
            unknown_fields.append(f"gate_{gname}_{qtuple}.error_rate")
        if dur is None:
            unknown_fields.append(f"gate_{gname}_{qtuple}.duration_s")
        norm_gates.append(
            GateCalibration(
                gate=gname,
                qubits=qtuple,
                error_rate=err,
                duration_s=dur,
                provenance=str(rg.get("provenance", "calibration_snapshot")),
            )
        )

    edges = extract_coupling_edges(raw)
    for e in edges:
        _check_prob(e.error_rate, f"edge ({e.control},{e.target}).error_rate")
        _check_positive_optional(e.duration_s, f"edge ({e.control},{e.target}).duration_s")

    payload = {
        "schema_version": str(raw.get("schema_version", "1.0.0")),
        "backend_name": str(raw["backend_name"]),
        "backend_version": str(raw["backend_version"]),
        "source_type": str(raw["source_type"]),
        "captured_at_utc": str(raw["captured_at_utc"]),
        "n_qubits": n_qubits,
        "basis_gates": sorted({str(g).lower() for g in raw["basis_gates"]}),
        "qubits": [q.to_dict() for q in norm_qubits],
        "gate_properties": [g.to_dict() for g in norm_gates],
        "coupling_edges": [e.to_dict() for e in edges],
        "unknown_fields": sorted(set(unknown_fields)),
    }
    snap_hash = compute_snapshot_hash(payload)

    return HardwareCalibration(
        schema_version=payload["schema_version"],
        backend_name=payload["backend_name"],
        backend_version=payload["backend_version"],
        source_type=payload["source_type"],
        captured_at_utc=payload["captured_at_utc"],
        n_qubits=payload["n_qubits"],
        basis_gates=tuple(payload["basis_gates"]),
        qubits=tuple(norm_qubits),
        gate_properties=tuple(norm_gates),
        coupling_edges=tuple(edges),
        unknown_fields=tuple(payload["unknown_fields"]),
        snapshot_hash=snap_hash,
    )
