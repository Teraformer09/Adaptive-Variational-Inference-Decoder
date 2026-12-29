"""
Pulse-to-Noise Bridge (Layer 1 — WP 2.5 Co-Dependency).

Explicitly couples the isolated pulse-physics Hamiltonian simulator with the
Qiskit Aer / Runtime circuit-level execution path:
  - Reverse link (calibration/circuit -> pulse): reads physical edge durations
    from `HardwareCalibration` (same snapshot consumed by Runtime & Aer).
  - Forward link (pulse -> noise_models -> Aer): converts exact coherent error
    unitary E = U_ideal† U_actual into validated Pauli-twirled `CorrelatedPairEvent`
    records tagged `provenance_label="pulse_hamiltonian_twirl"`.
"""

from __future__ import annotations

from typing import List, Tuple

from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration
from simulation.stimulus.hardware.noise_models.correlated_noise_model import CorrelatedPairEvent
from simulation.stimulus.hardware.pulse_physics.pulse_experiment_runner import (
    PulsePairExperimentResult,
    run_pulse_pair_experiment,
)


def extract_twirled_events_from_pulse(
    pulse_result: PulsePairExperimentResult,
    *,
    trigger_gate: str = "cx",
    min_prob_threshold: float = 1.0e-8,
) -> List[CorrelatedPairEvent]:
    """Convert non-identity Pauli-twirled probabilities from a pulse simulation into CorrelatedPairEvent items."""
    labels = pulse_result.error_summary["twirled_pauli_labels"]
    probs = pulse_result.error_summary["twirled_pauli_probabilities"]
    events: List[CorrelatedPairEvent] = []
    for lbl, p in zip(labels, probs):
        if lbl == "II":
            continue
        prob = float(p)
        if prob >= min_prob_threshold:
            events.append(
                CorrelatedPairEvent(
                    pair=pulse_result.pair,
                    pauli_type=str(lbl),
                    event_rate=prob,
                    trigger_gate=trigger_gate,
                    temporal_law="iid_per_gate",
                    provenance_label="pulse_hamiltonian_twirl",
                )
            )
    return events


def build_pulse_derived_events_for_edges(
    calibration: HardwareCalibration,
    pairs: List[Tuple[int, int]],
    *,
    gate_name: str = "cx",
    drive_amp_q0_hz: float = 0.0,
    zz_hz: float = 1.5e5,
    xx_hz: float = 0.0,
    xz_hz: float = 0.0,
    pulse_shape: str = "gaussian",
    timesteps: int = 24,
) -> tuple[List[PulsePairExperimentResult], List[CorrelatedPairEvent]]:
    pulse_results: List[PulsePairExperimentResult] = []
    events: List[CorrelatedPairEvent] = []
    seen = set()
    for u, v in pairs:
        key = (int(u), int(v))
        if key in seen:
            continue
        seen.add(key)
        pr = run_pulse_pair_experiment(
            calibration,
            key,
            gate_name=gate_name,
            drive_amp_q0_hz=drive_amp_q0_hz,
            zz_hz=zz_hz,
            xx_hz=xx_hz,
            xz_hz=xz_hz,
            pulse_shape=pulse_shape,
            timesteps=timesteps,
        )
        pulse_results.append(pr)
        events.extend(extract_twirled_events_from_pulse(pr, trigger_gate=gate_name))
    return pulse_results, events
