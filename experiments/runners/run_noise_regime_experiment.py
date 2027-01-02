"""Noise-Regime Matrix Runner (AVID V4 — E3/E4/E5)."""

from __future__ import annotations

from typing import Dict, List

from simulation.runtime.simulation_orchestrator import V4SimulatedEpisode, simulate_v4_episode


def run_noise_regime_episodes(
    *,
    distance: int,
    calibration_json: str,
    seeds: tuple[int, ...] = (2026, 2027, 2028),
    rounds: int = 3,
    shots: int = 64,
) -> List[V4SimulatedEpisode]:
    regimes = [
        ("R_S", 1.0, 1.0, 0.0, 0.0, 0.0, 0.6),
        ("R_P", 0.5, 0.8, 2.0e5, 3.0e4, 1.5e4, 1.3),
        ("R_B", 2.5, 1.5, 3.2e5, 5.0e4, 2.5e4, 1.8),
    ]
    episodes: List[V4SimulatedEpisode] = []
    for sd in seeds:
        for reg, gs, rs, zz, xx, xz, ds in regimes:
            episodes.append(
                simulate_v4_episode(
                    episode_id=f"d{distance}_{reg}_s{sd}",
                    distance=distance,
                    calibration_json=calibration_json,
                    master_seed=int(sd),
                    rounds=rounds,
                    shots=shots,
                    regime_label=reg,
                    gate_scale=gs,
                    readout_scale=rs,
                    zz_mean_hz=zz,
                    xx_mean_hz=xx,
                    xz_mean_hz=xz,
                    drive_scale=ds,
                    timesteps=16,
                )
            )
    return episodes
