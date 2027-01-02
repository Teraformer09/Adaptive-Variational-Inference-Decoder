"""Phase 10 performance test (T103): Noise generation throughput measurement."""

from __future__ import annotations

import time

import numpy as np

from simulation.stimulus.hardware.noise.spatial_correlated_generator import generate_sparse_coupling_trajectories


def test_noise_generation_throughput_recorded():
    edges = [(i, i + 1) for i in range(12)]
    t0 = time.perf_counter()
    traj = generate_sparse_coupling_trajectories(
        edges, n_steps=64, active_k=4, zz_mean_hz=1.5e5, xx_mean_hz=2.0e4, xz_mean_hz=1.0e4, seed=10301
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"T103 noise_12edges_64steps_ms={elapsed_ms:.3f}")
    assert np.isfinite(elapsed_ms) and elapsed_ms >= 0.0
    assert traj.zz_hz.shape == (12, 64)
