"""Hardware Calibration Manifest Builder (Layer 1 — WP 1.2 / 2.5)."""

from __future__ import annotations

from typing import Dict

from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration


def build_hardware_manifest(calibration: HardwareCalibration) -> Dict[str, object]:
    return {
        "manifest_type": "hardware_manifest_v1",
        "backend_name": calibration.backend_name,
        "backend_version": calibration.backend_version,
        "source_type": calibration.source_type,
        "captured_at_utc": calibration.captured_at_utc,
        "n_qubits": calibration.n_qubits,
        "basis_gates": list(calibration.basis_gates),
        "unknown_fields": list(calibration.unknown_fields),
        "snapshot_hash": calibration.snapshot_hash,
    }
