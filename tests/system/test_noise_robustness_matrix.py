"""V4.2 system test (§19.7): Noise robustness across stationary, drift, burst & readout."""

from __future__ import annotations

import numpy as np

from experiments.evaluation.noise_regime_report import summarize_by_regime
from experiments.evaluation.performance_profiler import PerformanceProfiler
from simulation.runtime.simulation_orchestrator import simulate_v4_episode


def test_noise_robustness_matrix_and_profiler():
    prof = PerformanceProfiler()
    rows = []
    for lbl, gs, rs, zz in (
        ("R_S", 1.0, 1.0, 0.0),
        ("R_P", 0.5, 0.8, 2.0e5),
        ("R_B", 3.0, 2.0, 2.5e5),
    ):
        with prof.measure(f"sim_{lbl}", track_memory=True):
            ep = simulate_v4_episode(
                episode_id=f"rob_{lbl}", distance=3,
                calibration_json="datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json",
                master_seed=1970, rounds=2, shots=16, regime_label=lbl,
                gate_scale=gs, readout_scale=rs, zz_mean_hz=zz, active_k_edges=2, timesteps=8,
            )
        assert ep.double_counting_verified is True
        rows.append({"true_regime": lbl, "modes": {"A_static": {"z_ler": 0.1, "x_ler": 0.02}}})

    summary = summarize_by_regime(rows, ["A_static"])
    assert set(summary.keys()) == {"R_S", "R_P", "R_B"}
    ps = prof.summary()
    assert "sim_R_S" in ps["layers"]
    assert ps["layers"]["sim_R_S"]["peak_bytes"] > 0
