"""T35 — Adaptation stability under stationary noise & conservative hold."""

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import AlignedRoundObservation


def test_conservative_hold_prevents_unnecessary_weight_writes() -> None:
    w0 = probs_to_q7_8_vector(np.full(9, 0.01))
    sb = ShadowBankManager(w0)
    obs = AlignedRoundObservation(0, np.array([0.01, 0.01, 0.01, 0.01, 0.02, 0.02]), np.zeros(5), 0.0, "syndrome_only_fallback")
    est = estimate_noise_parameters(obs, action_mode="a_H_conservative_hold")
    committed, w_now = propose_and_commit_weights(est, sb, 9, confidence=0.9, action_mode="a_H_conservative_hold")
    assert committed is False
    assert sb.epoch == 0
    assert np.array_equal(w_now, w0)
