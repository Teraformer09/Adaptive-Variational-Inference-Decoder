"""T51 — Unit tests for decoder_weight_mapper, adaptation_controller, shadow_bank & safety."""

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.adaptation_safety import validate_candidate_weights
from avid.layer2.adaptation.decoder_weight_mapper import prob_to_q7_8_llr, probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.observation_aligner import AlignedRoundObservation


def test_adaptation_unit_llr_and_shadow_bank() -> None:
    # Exact check: p=0.5 -> LLR = ln(1) = 0 -> Q7.8 = 0; p=0.01 -> round(256*ln(99)) = 1176
    assert prob_to_q7_8_llr(0.5) == 0
    assert prob_to_q7_8_llr(0.01) == round(256.0 * np.log(99.0))
    assert validate_candidate_weights(probs_to_q7_8_vector(np.array([0.01, 0.1])), confidence=0.8)[0] is True

    sb = ShadowBankManager(probs_to_q7_8_vector(np.full(9, 0.01)))
    obs = AlignedRoundObservation(0, np.array([0.05] * 6), np.zeros(5), 0.0, "syndrome_only_fallback")
    est = estimate_noise_parameters(obs)
    ok, _ = propose_and_commit_weights(est, sb, 9, confidence=0.9)
    assert ok is True and sb.epoch == 1
