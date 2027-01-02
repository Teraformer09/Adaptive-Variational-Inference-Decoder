"""Phase 10 robustness test (T109): Missing control trace triggers safe syndrome-only fallback."""

from __future__ import annotations

import numpy as np

from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import align_episode_observations


def test_missing_control_trace_falls_back_safely():
    syn = {
        "rounds": 3,
        "sX": np.zeros((4, 3, 4), dtype=np.uint8).tolist(),
        "sZ": np.zeros((4, 3, 4), dtype=np.uint8).tolist(),
        "dX": np.ones((4, 3, 4), dtype=np.uint8).tolist(),
        "dZ": np.zeros((4, 3, 4), dtype=np.uint8).tolist(),
    }
    obs_list = align_episode_observations(syn, None, enable_control=True)
    assert len(obs_list) == 3
    for obs in obs_list:
        assert obs.control_valid == 0.0
        assert obs.used_mode == "syndrome_only_fallback"
        est = estimate_noise_parameters(obs)
        assert est.used_control_context is False
        assert np.isfinite(est.p_single) and np.isfinite(est.p_pair)
