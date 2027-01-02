"""Calibration-Derived Gate Noise Model (Layer 1 — WP 2.2)."""

from __future__ import annotations

from typing import Dict, List, Tuple

from qiskit_aer.noise import NoiseModel

from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration
from simulation.stimulus.hardware.noise_models.pauli_channel_model import depolarizing_as_pauli


def attach_gate_noise(
    noise_model: NoiseModel,
    calibration: HardwareCalibration,
    *,
    allowed_physical_qubits: set[int] | None = None,
    scale_factor: float = 1.0,
) -> List[Dict[str, object]]:
    """
    Bind gate errors strictly to physical (gate, qubit_tuple) pairs from `HardwareCalibration`.
    Returns an explicit calibration-to-instruction audit table.
    """
    if scale_factor < 0.0:
        raise ValueError(f"scale_factor must be >= 0, got {scale_factor}")

    audit: List[Dict[str, object]] = []
    for g in calibration.gate_properties:
        if allowed_physical_qubits is not None and not all(q in allowed_physical_qubits for q in g.qubits):
            continue
        if g.error_rate is None:
            audit.append(
                {
                    "gate": g.gate,
                    "qubits": list(g.qubits),
                    "error_rate": None,
                    "status": "skipped_missing_calibration_value",
                    "provenance": g.provenance,
                }
            )
            continue
        p = min(max(g.error_rate * scale_factor, 0.0), 1.0)
        if p == 0.0:
            audit.append(
                {
                    "gate": g.gate,
                    "qubits": list(g.qubits),
                    "error_rate": 0.0,
                    "status": "zero_error_identity",
                    "provenance": g.provenance,
                }
            )
            continue
        n_q = len(g.qubits)
        if n_q not in (1, 2):
            continue
        spec = depolarizing_as_pauli(n_q, p, provenance=g.provenance)
        noise_model.add_quantum_error(spec.to_aer_error(), g.gate, list(g.qubits))
        audit.append(
            {
                "gate": g.gate,
                "qubits": list(g.qubits),
                "error_rate": p,
                "duration_s": g.duration_s,
                "status": "bound_to_aer",
                "provenance": g.provenance,
            }
        )
    return audit
