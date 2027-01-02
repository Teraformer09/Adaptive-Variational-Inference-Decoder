"""Phase 10 performance test (T104): Observation build latency for d=3 and d=5."""

from __future__ import annotations

import time

import numpy as np

from avid.layer2.observation.graph_observation_builder import build_graph_observation
from simulation.reference.code_model.code_registry import load_code_profile


def test_observation_build_latency_d3_d5():
    for d in (3, 5):
        prof = load_code_profile(d)
        syn = {
            "rounds": 3,
            "sX": np.zeros((16, 3, prof.n_x_checks), dtype=np.uint8).tolist(),
            "sZ": np.zeros((16, 3, prof.n_z_checks), dtype=np.uint8).tolist(),
            "dX": np.zeros((16, 3, prof.n_x_checks), dtype=np.uint8).tolist(),
            "dZ": np.zeros((16, 3, prof.n_z_checks), dtype=np.uint8).tolist(),
        }
        ctrl = {"n_ops": 32, "n_2q_ops": 16, "n_overlapping_ops": 4, "mean_duration_s": 5e-7, "mean_delivered_cmd_ratio": 1.0}
        t0 = time.perf_counter()
        g = build_graph_observation(prof, syn, ctrl, round_index=1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"T104 obs_build_d{d}_ms={elapsed_ms:.3f}")
        assert np.isfinite(elapsed_ms) and elapsed_ms >= 0.0
        assert len(g.node_ids) == prof.n_data + prof.n_x_checks + prof.n_z_checks
