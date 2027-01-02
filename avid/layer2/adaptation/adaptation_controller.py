"""Layer 2 Adaptation Controller uniting estimator, policy, and shadow bank (AVID V4)."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import NoiseEstimateResult


def propose_and_commit_weights(
    estimate: NoiseEstimateResult,
    shadow_bank: ShadowBankManager,
    n_data: int,
    *,
    confidence: float,
    min_confidence: float = 0.35,
    action_mode: str = "a_M_mixed_model",
) -> tuple[bool, np.ndarray]:
    if action_mode == "a_H_conservative_hold":
        return False, shadow_bank.active_weights
    eff_p = float(np.clip(estimate.p_single + estimate.p_pair, 1.0e-5, 0.49))
    probs = np.full(n_data, eff_p, dtype=float)
    cand_q7_8 = probs_to_q7_8_vector(probs)
    committed = shadow_bank.stage_and_commit(
        cand_q7_8, confidence=confidence, min_confidence=min_confidence, safe_boundary=True
    )
    return committed, shadow_bank.active_weights
