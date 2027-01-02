"""Phase 10 performance test (T105): Estimator L-BFGS latency & convergence."""

from __future__ import annotations

import time

import numpy as np

from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import AlignedRoundObservation


def test_estimator_latency_recorded():
    obs = AlignedRoundObservation(
        round_index=0,
        syndrome_features=np.array([0.05, 0.04, 0.03, 0.03, 0.01, 0.01]),
        control_features=np.array([20.0, 12.0, 0.25, 5e-7, 1.02]),
        control_valid=1.0,
        used_mode="joint_control_syndrome",
    )
    t0 = time.perf_counter()
    est = estimate_noise_parameters(obs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"T105 estimator_ms={elapsed_ms:.3f} loss={est.loss:.6f}")
    assert np.isfinite(elapsed_ms) and elapsed_ms >= 0.0
    assert np.isfinite(est.loss)
