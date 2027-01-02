"""Single-Episode Memory Experiment Runner (AVID V4)."""

from __future__ import annotations

from typing import Dict

from simulation.runtime.simulation_orchestrator import simulate_v4_episode


def run_memory_experiment(
    *,
    distance: int,
    calibration_json: str,
    master_seed: int = 2026,
    rounds: int = 3,
    shots: int = 64,
    schedule_mode: str = "sequential_css",
    zz_mean_hz: float = 0.0,
) -> Dict[str, object]:
    ep = simulate_v4_episode(
        episode_id=f"mem_d{distance}_s{master_seed}",
        distance=distance,
        calibration_json=calibration_json,
        master_seed=master_seed,
        rounds=rounds,
        shots=shots,
        schedule_mode=schedule_mode,
        zz_mean_hz=zz_mean_hz,
    )
    return {
        "episode_id": ep.episode_id,
        "distance": ep.distance,
        "circuit_hash": ep.circuit_hash,
        "sync_stats": ep.sync_stats,
        "double_counting_verified": ep.double_counting_verified,
        "pulse_mean_infidelity": ep.pulse_mean_infidelity,
    }
