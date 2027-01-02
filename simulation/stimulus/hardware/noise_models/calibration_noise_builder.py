"""
Calibration-to-Noise Builder (Layer 1 — WP 2.2 & 2.3).

Consumes strictly a normalized `HardwareCalibration` snapshot (never raw
provider JSON), optional explicit `CorrelatedPairEvent` items (e.g. from
`crosstalk_model` or `pulse_to_noise_bridge`), and returns a validated Qiskit
Aer `NoiseModel` alongside its complete instruction-binding audit record.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from qiskit_aer.noise import NoiseModel

from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration
from simulation.stimulus.hardware.noise_models.correlated_noise_model import (
    CorrelatedPairEvent,
    attach_correlated_events,
)
from simulation.stimulus.hardware.noise_models.gate_noise_model import attach_gate_noise
from simulation.stimulus.hardware.noise_models.noise_model_validator import validate_noise_model
from simulation.stimulus.hardware.noise_models.readout_noise_model import attach_readout_noise


@dataclass(frozen=True)
class BuiltNoiseModel:
    noise_model: NoiseModel
    calibration_snapshot_hash: str
    basis_gates: tuple[str, ...]
    gate_audit: List[Dict[str, object]]
    readout_audit: List[Dict[str, object]]
    correlated_audit: List[Dict[str, object]]
    validation_report: Dict[str, object]

    def to_audit_dict(self) -> Dict[str, object]:
        return {
            "calibration_snapshot_hash": self.calibration_snapshot_hash,
            "basis_gates": list(self.basis_gates),
            "gate_audit": self.gate_audit,
            "readout_audit": self.readout_audit,
            "correlated_audit": self.correlated_audit,
            "validation_report": self.validation_report,
        }


def build_noise_model_from_calibration(
    calibration: HardwareCalibration,
    *,
    allowed_physical_qubits: Optional[set[int]] = None,
    gate_scale: float = 1.0,
    readout_scale: float = 1.0,
    correlated_events: Sequence[CorrelatedPairEvent] = (),
) -> BuiltNoiseModel:
    nm = NoiseModel(basis_gates=list(calibration.basis_gates))
    gate_audit = attach_gate_noise(
        nm, calibration, allowed_physical_qubits=allowed_physical_qubits, scale_factor=gate_scale
    )
    readout_audit = attach_readout_noise(
        nm, calibration, allowed_physical_qubits=allowed_physical_qubits, scale_factor=readout_scale
    )
    correlated_audit = attach_correlated_events(nm, list(correlated_events))
    validation = validate_noise_model(nm)
    if not validation["is_valid"]:
        raise ValueError(f"Constructed NoiseModel failed validation: {validation['errors']}")

    return BuiltNoiseModel(
        noise_model=nm,
        calibration_snapshot_hash=calibration.snapshot_hash,
        basis_gates=calibration.basis_gates,
        gate_audit=gate_audit,
        readout_audit=readout_audit,
        correlated_audit=correlated_audit,
        validation_report=validation,
    )
