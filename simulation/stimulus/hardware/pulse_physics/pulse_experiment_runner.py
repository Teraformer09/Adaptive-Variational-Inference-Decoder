"""
Pulse Experiment Runner (Layer 1 — WP 2.4).

Accepts calibration-derived gate duration (co-dependency from Runtime/Aer
`HardwareCalibration` -> pulse physics!) plus explicit synthetic/characterized
coupling parameters (`ZZ`, `XX`, `XZ`), evolves ideal vs perturbed Hamiltonians,
and returns diagnostics + coherent/Pauli-twirled error summary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration
from simulation.stimulus.hardware.pulse_physics.coherent_error_model import (
    summarize_coherent_vs_pauli,
)
from simulation.stimulus.hardware.pulse_physics.control_pulse_model import ControlPulseEnvelope
from simulation.stimulus.hardware.pulse_physics.dynamics_backend import (
    DynamicsEvolutionResult,
    evolve_unitary,
)
from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import TwoQubitHamiltonianSpec


@dataclass(frozen=True)
class PulsePairExperimentResult:
    pair: Tuple[int, int]
    gate_name: str
    duration_s: float
    calibration_snapshot_hash: str
    hamiltonian_spec: TwoQubitHamiltonianSpec
    ideal_evolution: DynamicsEvolutionResult
    perturbed_evolution: DynamicsEvolutionResult
    error_summary: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        return {
            "execution_class": "pulse simulation",
            "pair": list(self.pair),
            "gate_name": self.gate_name,
            "duration_s": self.duration_s,
            "calibration_snapshot_hash": self.calibration_snapshot_hash,
            "coupling_hz": {
                "zz_hz": self.hamiltonian_spec.zz_hz,
                "xx_hz": self.hamiltonian_spec.xx_hz,
                "xz_hz": self.hamiltonian_spec.xz_hz,
                "provenance_label": self.hamiltonian_spec.provenance_label,
            },
            "ideal_diagnostics": self.ideal_evolution.diagnostics_dict(),
            "perturbed_diagnostics": self.perturbed_evolution.diagnostics_dict(),
            "error_summary": self.error_summary,
        }


def run_pulse_pair_experiment(
    calibration: HardwareCalibration,
    pair: Tuple[int, int],
    *,
    gate_name: str = "cx",
    drive_amp_q0_hz: float = 0.0,
    drive_amp_q1_hz: float = 0.0,
    zz_hz: float = 1.5e5,
    xx_hz: float = 0.0,
    xz_hz: float = 0.0,
    pulse_shape: str = "gaussian",
    timesteps: int = 40,
    provenance_label: str = "declared_synthetic_assumption",
    fallback_duration_s: float = 5.2e-7,
) -> PulsePairExperimentResult:
    lookup = calibration.gate_lookup()
    gcal = lookup.get((gate_name.lower(), pair)) or lookup.get((gate_name.lower(), (pair[1], pair[0])))
    dur_s = gcal.duration_s if (gcal is not None and gcal.duration_s is not None) else fallback_duration_s

    env = ControlPulseEnvelope(shape=pulse_shape, duration_s=dur_s)

    ideal_spec = TwoQubitHamiltonianSpec(
        drive_amp_q0_hz=drive_amp_q0_hz,
        drive_amp_q1_hz=drive_amp_q1_hz,
        zz_hz=0.0,
        xx_hz=0.0,
        xz_hz=0.0,
        provenance_label="ideal_zero_coupling_reference",
    )
    pert_spec = TwoQubitHamiltonianSpec(
        drive_amp_q0_hz=drive_amp_q0_hz,
        drive_amp_q1_hz=drive_amp_q1_hz,
        zz_hz=zz_hz,
        xx_hz=xx_hz,
        xz_hz=xz_hz,
        provenance_label=provenance_label,
    )

    ideal_res = evolve_unitary(
        ideal_spec.build_drift(), ideal_spec.build_drive_operator(), env, timesteps=timesteps
    )
    pert_res = evolve_unitary(
        pert_spec.build_drift(), pert_spec.build_drive_operator(), env, timesteps=timesteps
    )
    err_summary = summarize_coherent_vs_pauli(ideal_res.unitary, pert_res.unitary)
    return PulsePairExperimentResult(
        pair=(int(pair[0]), int(pair[1])),
        gate_name=gate_name.lower(),
        duration_s=dur_s,
        calibration_snapshot_hash=calibration.snapshot_hash,
        hamiltonian_spec=pert_spec,
        ideal_evolution=ideal_res,
        perturbed_evolution=pert_res,
        error_summary=err_summary,
    )
