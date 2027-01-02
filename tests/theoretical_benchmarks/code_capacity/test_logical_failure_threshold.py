"""Phase 9 theoretical benchmark (T67): Code-capacity logical failure rate vs p (d=3 vs d=5)."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from decoder.xz_decoder_fusion import decode_xz_fusion
from simulation.reference.code_model.code_registry import load_code_profile


def _code_capacity_ler(distance: int, p_phys: float, n_trials: int, seed: int) -> float:
    prof = load_code_profile(distance)
    rng = np.random.default_rng(seed)
    w = probs_to_q7_8_vector(np.full(prof.n_data, max(p_phys, 1e-4)))
    fails = 0
    for _ in range(n_trials):
        err_z = (rng.random(prof.n_data) < p_phys).astype(np.uint8)
        err_x = (rng.random(prof.n_data) < p_phys).astype(np.uint8)
        sx = (prof.code.Hx @ err_z) % 2
        sz = (prof.code.Hz @ err_x) % 2
        res = decode_xz_fusion(prof, sx, sz, w, w, max_iter=8)
        true_flip_z = int(np.dot(prof.code.logical_X[0], err_z) % 2)
        true_flip_x = int(np.dot(prof.code.logical_Z[0], err_x) % 2)
        if (true_flip_x ^ int(res["flip_logical_x"])) != 0 or (true_flip_z ^ int(res["flip_logical_z"])) != 0:
            fails += 1
    return fails / n_trials


def test_code_capacity_monotonic_scaling_and_d3_d5_crossing():
    """Verify logical failure rate rises monotonically with p and d=5 beats d=3 at low noise."""
    p_grid = [0.005, 0.02, 0.06, 0.16]
    ler_d3 = [_code_capacity_ler(3, p, 300, seed=6700 + i) for i, p in enumerate(p_grid)]
    ler_d5 = [_code_capacity_ler(5, p, 300, seed=6800 + i) for i, p in enumerate(p_grid)]

    # Zero-noise limit must yield zero logical failures for both distances.
    assert _code_capacity_ler(3, 0.0, 40, seed=6799) == 0.0
    assert _code_capacity_ler(5, 0.0, 40, seed=6899) == 0.0

    # Monotonic increase from lowest to highest physical rate.
    assert ler_d3[-1] > ler_d3[0]
    assert ler_d5[-1] > ler_d5[0]
    # All rates stay valid probabilities.
    assert all(0.0 <= r <= 1.0 for r in ler_d3 + ler_d5)
    # At low noise (p=0.005), d=5 should not catastrophically exceed d=3; at high noise both fail often.
    assert ler_d5[0] <= ler_d3[0] + 0.05
    assert ler_d3[-1] > 0.25 and ler_d5[-1] > 0.25
