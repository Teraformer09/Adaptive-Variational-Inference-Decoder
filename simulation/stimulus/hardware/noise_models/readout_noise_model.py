"""Per-Qubit Readout Assignment Matrix Noise Model (Layer 1 — WP 2.2)."""

from __future__ import annotations

from typing import Dict, List

from qiskit_aer.noise import NoiseModel, ReadoutError

from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration


def attach_readout_noise(
    noise_model: NoiseModel,
    calibration: HardwareCalibration,
    *,
    allowed_physical_qubits: set[int] | None = None,
    scale_factor: float = 1.0,
) -> List[Dict[str, object]]:
    """Attach validated 2x2 row-stochastic readout errors per physical qubit."""
    if scale_factor < 0.0:
        raise ValueError(f"scale_factor must be >= 0, got {scale_factor}")

    audit: List[Dict[str, object]] = []
    for qc in calibration.qubits:
        if allowed_physical_qubits is not None and qc.qubit_index not in allowed_physical_qubits:
            continue
        if qc.readout_assignment_matrix is None:
            audit.append(
                {
                    "qubit": qc.qubit_index,
                    "status": "skipped_missing_readout_matrix",
                }
            )
            continue
        p01 = min(max(qc.readout_assignment_matrix[0][1] * scale_factor, 0.0), 1.0)
        p10 = min(max(qc.readout_assignment_matrix[1][0] * scale_factor, 0.0), 1.0)
        mat = [[1.0 - p01, p01], [p10, 1.0 - p10]]
        noise_model.add_readout_error(ReadoutError(mat), [qc.qubit_index])
        audit.append(
            {
                "qubit": qc.qubit_index,
                "p01": p01,
                "p10": p10,
                "status": "bound_to_aer",
            }
        )
    return audit
