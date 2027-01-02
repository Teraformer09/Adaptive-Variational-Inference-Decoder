"""Layer 2 Adaptation Controller uniting NoiseBelief, projection & shadow bank (AVID V4.2)."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import (
    StructuredDecoderWeights,
    belief_to_decoder_weights,
    probs_to_q7_8_vector,
)
from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_belief import NoiseBelief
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
    """Legacy scalar compatibility path preserved for V4.0/V4.1 callers."""
    if action_mode == "a_H_conservative_hold":
        return False, shadow_bank.active_weights
    eff_p = float(np.clip(estimate.p_single + estimate.p_pair, 1.0e-5, 0.49))
    probs = np.full(n_data, eff_p, dtype=float)
    cand_q7_8 = probs_to_q7_8_vector(probs)
    committed = shadow_bank.stage_and_commit(
        cand_q7_8, confidence=confidence, min_confidence=min_confidence, safe_boundary=True
    )
    return committed, shadow_bank.active_weights


def propose_and_commit_belief(
    belief: NoiseBelief,
    registry: PairEdgeRegistry,
    shadow_bank: ShadowBankManager,
    *,
    decoder_mode: str = "correlated_bp",
    min_confidence: float = 0.35,
    min_weight_delta: float = 0.01,
    action_mode: str = "a_M_mixed_model",
    safe_boundary: bool = True,
) -> Tuple[bool, StructuredDecoderWeights, str]:
    """Primary V4.2 path preserving spatial X/Z & pair-factor structure into active bank."""
    if action_mode == "a_H_conservative_hold":
        active = shadow_bank.active_structured or belief_to_decoder_weights(belief, registry, decoder_mode=decoder_mode)
        return False, active, "conservative_hold"

    candidate = belief_to_decoder_weights(belief, registry, decoder_mode=decoder_mode)
    prev = shadow_bank.active_structured
    if prev is not None and prev.decoder_mode == candidate.decoder_mode and prev.profile_hash == candidate.profile_hash:
        dx = float(np.max(np.abs(candidate.x_llr_float - prev.x_llr_float)))
        dz = float(np.max(np.abs(candidate.z_llr_float - prev.z_llr_float)))
        pair_changed = (
            candidate.pair_xx_probs != prev.pair_xx_probs
            or candidate.pair_zz_probs != prev.pair_zz_probs
            or candidate.pair_xz_probs != prev.pair_xz_probs
        )
        if max(dx, dz) < float(min_weight_delta) and not pair_changed:
            return False, prev, "below_min_meaningful_delta"

    committed = shadow_bank.stage_and_commit_structured(
        candidate,
        expected_profile_hash=registry.profile_hash,
        confidence=belief.confidence,
        min_confidence=min_confidence,
        safe_boundary=safe_boundary,
    )
    reason = "committed" if committed else str(shadow_bank.commit_log[-1].get("reason", "rejected"))
    active_out = shadow_bank.active_structured or candidate
    return committed, active_out, reason
