"""Phase 10 performance test (T108): Memory footprint scaling for d=3 vs d=5."""

from __future__ import annotations

import tracemalloc

import numpy as np

from avid.layer2.observation.graph_observation_builder import build_graph_observation
from simulation.reference.code_model.code_registry import load_code_profile


def test_graph_memory_scaling_recorded():
    peaks = {}
    for d in (3, 5):
        prof = load_code_profile(d)
        syn = {
            "rounds": 2,
            "sX": np.zeros((16, 2, prof.n_x_checks), dtype=np.uint8).tolist(),
            "sZ": np.zeros((16, 2, prof.n_z_checks), dtype=np.uint8).tolist(),
            "dX": np.zeros((16, 2, prof.n_x_checks), dtype=np.uint8).tolist(),
            "dZ": np.zeros((16, 2, prof.n_z_checks), dtype=np.uint8).tolist(),
        }
        tracemalloc.start()
        obs = [build_graph_observation(prof, syn, None, round_index=0, enable_control=False) for _ in range(10)]
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks[d] = peak
        assert len(obs) == 10
    print(f"T108 peak_bytes d3={peaks[3]} d5={peaks[5]}")
    assert peaks[3] > 0 and peaks[5] >= peaks[3]
