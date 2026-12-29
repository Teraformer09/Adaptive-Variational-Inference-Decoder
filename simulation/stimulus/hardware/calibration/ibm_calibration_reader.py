"""IBM Quantum Backend Calibration Reader (Layer 1 — WP 1.2)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List


def read_from_ibm_backend(backend: Any) -> Dict[str, Any]:
    """
    Extract raw calibration properties from a Qiskit Runtime `Backend` / `Target` object
    without importing `qiskit.pulse` or persisting credentials.
    """
    target = backend.target
    n_qubits = int(target.num_qubits)
    basis_gates = sorted(str(g).lower() for g in target.operation_names if g not in ("measure", "reset", "delay", "barrier"))
    captured = datetime.now(timezone.utc).isoformat()

    qubits: List[Dict[str, Any]] = []
    for q in range(n_qubits):
        qp = target.qubit_properties[q] if getattr(target, "qubit_properties", None) else None
        entry: Dict[str, Any] = {
            "qubit_index": q,
            "t1_s": float(qp.t1) if qp is not None and qp.t1 is not None else None,
            "t2_s": float(qp.t2) if qp is not None and qp.t2 is not None else None,
            "frequency_hz": float(qp.frequency) if qp is not None and qp.frequency is not None else None,
            "readout_error": None,
        }
        if "measure" in target.operation_names and (q,) in target["measure"]:
            mprop = target["measure"][(q,)]
            if mprop is not None and mprop.error is not None:
                entry["readout_error"] = float(mprop.error)
        qubits.append(entry)

    gate_properties: List[Dict[str, Any]] = []
    coupling_edges: List[Dict[str, Any]] = []
    for op_name in target.operation_names:
        if op_name in ("measure", "reset", "delay", "barrier"):
            continue
        qargs_map = target[op_name]
        for qargs, prop in qargs_map.items():
            if qargs is None:
                continue
            qt = [int(x) for x in qargs]
            err = float(prop.error) if prop is not None and prop.error is not None else None
            dur = float(prop.duration) if prop is not None and prop.duration is not None else None
            gate_properties.append(
                {
                    "gate": str(op_name).lower(),
                    "qubits": qt,
                    "error_rate": err,
                    "duration_s": dur,
                    "provenance": "ibm_runtime_target",
                }
            )
            if len(qt) == 2:
                coupling_edges.append(
                    {
                        "control": qt[0],
                        "target": qt[1],
                        "gate_name": str(op_name).lower(),
                        "error_rate": err,
                        "duration_s": dur,
                    }
                )

    return {
        "schema_version": "1.0.0",
        "backend_name": str(getattr(backend, "name", "unknown_ibm_backend")),
        "backend_version": str(getattr(backend, "backend_version", "unknown")),
        "source_type": "ibm_runtime_live",
        "captured_at_utc": captured,
        "n_qubits": n_qubits,
        "basis_gates": basis_gates,
        "qubits": qubits,
        "gate_properties": gate_properties,
        "coupling_edges": coupling_edges,
    }
