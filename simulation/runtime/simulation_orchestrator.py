"""
AVID V4 Simulation Orchestrator (Layer 1A + 1B + 1C + Telemetry).

Produces strictly separated:
  - Output A: timestamped control trace (commanded & delivered; NO fault oracle)
  - Output B: observed syndrome stream (non-leaky)
  - Evaluation-only: isolated GroundTruthRecorder entry
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.runtime.circuit_reconfiguration_manager import CircuitReconfigurationManager
from simulation.runtime.experiment_seed_manager import ExperimentSeedManager
from simulation.stimulus.hardware.adapters.result_to_trajectory import execution_result_to_trajectory
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig
from simulation.stimulus.hardware.execution.aer_executor import run_aer_execution
from simulation.stimulus.hardware.noise.calibration_noise_builder import build_noise_model_from_calibration
from simulation.stimulus.hardware.noise.spatial_correlated_generator import generate_sparse_coupling_trajectories
from simulation.stimulus.hardware.noise.stochastic_fault_injector import filter_and_validate_events
from simulation.stimulus.hardware.noise_models.correlated_noise_model import CorrelatedPairEvent
from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair
from simulation.stimulus.hardware.pulse.pulse_schedule_builder import build_pulse_schedule
from simulation.stimulus.hardware.pulse_physics.coherent_error_model import pauli_twirl_channel_2q
from simulation.stimulus.hardware.topology.coupling_graph import build_coupling_graph
from simulation.stimulus.hardware.topology.qubit_layout_mapper import map_code_to_topology
from simulation.stimulus.telemetry.control_trace_recorder import ControlTraceRecorder
from simulation.stimulus.telemetry.ground_truth_recorder import GroundTruthRecorder
from simulation.stimulus.telemetry.syndrome_recorder import SyndromeRecorder
from simulation.stimulus.telemetry.timestamp_synchronizer import synchronize_control_and_syndrome


@dataclass(frozen=True)
class V4SimulatedEpisode:
    episode_id: str
    distance: int
    rounds: int
    regime_label: str
    circuit_hash: str
    control_summary_by_round: Dict[int, Dict[str, object] | None]
    sync_stats: Dict[str, int]
    syndrome_inference_dict: Dict[str, Any]
    truth_eval_only: Dict[str, Any]
    double_counting_verified: bool
    pulse_mean_infidelity: float


    provenance: Dict[str, Any] = None  # type: ignore[assignment]


def _validate_episode_inputs(
    *,
    distance: int,
    rounds: int,
    shots: int,
    gate_scale: float,
    readout_scale: float,
    zz_mean_hz: float,
    xx_mean_hz: float,
    xz_mean_hz: float,
    drive_scale: float,
    active_k_edges: int,
    timesteps: int,
) -> None:
    if distance not in (3, 5):
        raise ValueError(f"Unsupported code distance {distance}; expected 3 or 5")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    if timesteps < 1:
        raise ValueError(f"timesteps must be >= 1, got {timesteps}")
    if active_k_edges < 0:
        raise ValueError(f"active_k_edges must be >= 0, got {active_k_edges}")
    for name, val in (
        ("gate_scale", gate_scale),
        ("readout_scale", readout_scale),
        ("zz_mean_hz", zz_mean_hz),
        ("xx_mean_hz", xx_mean_hz),
        ("xz_mean_hz", xz_mean_hz),
        ("drive_scale", drive_scale),
    ):
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")


def simulate_v4_episode(
    *,
    episode_id: str,
    distance: int,
    calibration_json: str,
    master_seed: int = 2026,
    rounds: int = 3,
    shots: int = 64,
    regime_label: str = "R_S",
    schedule_mode: str = "sequential_css",
    gate_scale: float = 1.0,
    readout_scale: float = 1.0,
    zz_mean_hz: float = 0.0,
    xx_mean_hz: float = 0.0,
    xz_mean_hz: float = 0.0,
    drive_scale: float = 1.0,
    active_k_edges: int = 4,
    timesteps: int = 20,
) -> V4SimulatedEpisode:
    _validate_episode_inputs(
        distance=distance,
        rounds=rounds,
        shots=shots,
        gate_scale=gate_scale,
        readout_scale=readout_scale,
        zz_mean_hz=zz_mean_hz,
        xx_mean_hz=xx_mean_hz,
        xz_mean_hz=xz_mean_hz,
        drive_scale=drive_scale,
        active_k_edges=active_k_edges,
        timesteps=timesteps,
    )
    seeds = ExperimentSeedManager(master_seed)
    profile = load_code_profile(distance)
    cal = load_calibration_from_json(calibration_json)
    graph = build_coupling_graph(cal)
    layout = map_code_to_topology(profile, graph, ancilla_strategy="one_per_check")
    if not layout.is_valid:
        raise ValueError(f"Invalid topology layout for d={distance}")

    cfg = DynamicCircuitConfig(
        config_id=episode_id,
        config_version="v4.0",
        distance=distance,
        rounds=rounds,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
        schedule_mode=schedule_mode,
    )
    built = CircuitReconfigurationManager().reconfigure(cfg)

    # Layer 1B: Build timestamped pulse schedule (commanded & delivered kept separate)
    sched = build_pulse_schedule(
        built.circuit,
        circuit_version="v4.0",
        seed=seeds.derive("pulse_schedule"),
        drive_scale=drive_scale,
    )
    ctrl_rec = ControlTraceRecorder()
    ctrl_rec.record_schedule(sched)

    # Layer 1C: Sparse AR(1) coupling trajectories -> coherent TV pulse evolution -> Pauli twirl
    twirled_events: List[CorrelatedPairEvent] = []
    infids: List[float] = []
    coh_edges = set()
    if zz_mean_hz > 0.0 or xx_mean_hz > 0.0 or xz_mean_hz > 0.0:
        uniq_edges = list({(min(a, b), max(a, b)) for a, b in layout.used_edges})
        traj_c = generate_sparse_coupling_trajectories(
            uniq_edges,
            n_steps=timesteps,
            active_k=active_k_edges,
            zz_mean_hz=zz_mean_hz,
            xx_mean_hz=xx_mean_hz,
            xz_mean_hz=xz_mean_hz,
            seed=seeds.derive("ar1_couplings"),
        )
        for i, pair in enumerate(traj_c.edges):
            ev = execute_time_varying_pulse_pair(
                pair,
                zz_hz_series=traj_c.zz_hz[i],
                xx_hz_series=traj_c.xx_hz[i],
                xz_hz_series=traj_c.xz_hz[i],
                timesteps=timesteps,
            )
            coh_edges.add(pair)
            infids.append(float(ev.error_summary["average_gate_infidelity"]))
            for lbl, p in zip(ev.error_summary["twirled_pauli_labels"], ev.error_summary["twirled_pauli_probabilities"]):
                if lbl != "II" and float(p) >= 1.0e-7:
                    # Bind in both directions present in layout
                    twirled_events.append(
                        CorrelatedPairEvent(
                            pair=pair,
                            pauli_type=str(lbl),
                            event_rate=float(p),
                            trigger_gate="cx",
                            temporal_law="ar1_time_varying",
                            provenance_label="pulse_hamiltonian_twirl",
                        )
                    )

    validated_events = filter_and_validate_events(
        twirled_events,
        allowed_edges=set(graph.to_edge_pairs()),
        coherent_owned_edges=coh_edges,
    )
    nm = build_noise_model_from_calibration(
        cal,
        gate_scale=gate_scale,
        readout_scale=readout_scale,
        correlated_events=validated_events,
    )
    res = run_aer_execution(
        built.circuit,
        circuit_hash=built.logical_circuit_hash,
        shots=shots,
        seed=seeds.derive("aer_shots"),
        noise_model=nm.noise_model,
    )
    traj = execution_result_to_trajectory(
        res,
        profile,
        trajectory_id=episode_id,
        rounds=rounds,
        logical_basis="Z",
        calibration_snapshot_hash=cal.snapshot_hash,
        noise_metadata={"regime_hint_forbidden": False, "n_correlated_events": len(validated_events)},
    )

    syn_rec = SyndromeRecorder()
    syn_rec.record(traj)
    aligned_ctrl, sync_stats = synchronize_control_and_syndrome(
        ctrl_rec.summarize_by_round(),
        list(range(rounds)),
    )

    gt_rec = GroundTruthRecorder()
    gt_rec.record(
        trajectory_id=episode_id,
        true_regime=regime_label,
        true_params={
            "gate_scale": gate_scale,
            "readout_scale": readout_scale,
            "zz_mean_hz": zz_mean_hz,
            "xx_mean_hz": xx_mean_hz,
            "xz_mean_hz": xz_mean_hz,
        },
        logical_outcomes=traj.truth_sidecar["logical_outcomes"],
    )

    # Verify no double-counting overlap between coherent-owned and stochastic-only events.
    double_counting_ok = all(
        (ev.pair not in coh_edges) or (ev.provenance_label == "pulse_hamiltonian_twirl")
        for ev in validated_events
    )
    provenance = {
        "implementation_version": "v4.1",
        "master_seed": seeds.master_seed,
        "code_profile_hash": profile.profile_hash,
        "calibration_snapshot_hash": cal.snapshot_hash,
        "logical_circuit_hash": built.logical_circuit_hash,
        "schedule_mode": schedule_mode,
        "derived_seeds": seeds.recorded_seeds(),
    }

    return V4SimulatedEpisode(
        episode_id=episode_id,
        distance=distance,
        rounds=rounds,
        regime_label=regime_label,
        circuit_hash=built.logical_circuit_hash,
        control_summary_by_round=aligned_ctrl,
        sync_stats=sync_stats,
        syndrome_inference_dict=syn_rec.records[0],
        truth_eval_only=gt_rec.export_for_evaluation_only()[0],
        double_counting_verified=double_counting_ok,
        pulse_mean_infidelity=float(np.mean(infids)) if infids else 0.0,
        provenance=provenance,
    )
