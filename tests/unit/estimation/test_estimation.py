"""T48 — Unit tests for noise_parameter_estimator, likelihood, lbfgs & uncertainty."""

import numpy as np

from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import AlignedRoundObservation


def test_estimator_modes_and_syndrome_only_fallback() -> None:
    obs_no_ctrl = AlignedRoundObservation(
        round_index=0,
        syndrome_features=np.array([0.05, 0.05, 0.05, 0.05, 0.1, 0.1]),
        control_features=np.zeros(5),
        control_valid=0.0,
        used_mode="syndrome_only_fallback",
    )
    est = estimate_noise_parameters(obs_no_ctrl, action_mode="a_B_burst_response")
    assert est.used_control_context is False
    assert abs(sum(est.regime_probs.values()) - 1.0) < 1e-12
    assert est.std_single > 0.0 and est.std_pair > 0.0
