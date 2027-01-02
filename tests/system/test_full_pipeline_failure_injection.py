"""V4.2 system test (§19.10): Full pipeline failure injection & active-bank preservation."""

from __future__ import annotations

import numpy as np
import pytest

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_belief
from avid.layer2.adaptation.decoder_weight_mapper import belief_to_decoder_weights
from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_belief import NoiseBelief
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_belief
from simulation.reference.code_model.code_registry import load_code_profile


def test_full_pipeline_failure_injection_preserves_active_bank():
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)

    b0 = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.01), p_z_single=np.full(9, 0.01),
        p_xx_pair={}, p_zz_pair={}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.9, validity={},
    )
    w0 = belief_to_decoder_weights(b0, reg, decoder_mode="correlated_bp")
    bank = ShadowBankManager(w0.z_llr_q7_8, initial_structured=w0)

    # No streams available -> explicit ValueError
    with pytest.raises(ValueError, match="no valid input stream"):
        estimate_noise_belief(prof, reg, syndrome_features=None, control_features=None, mode="joint")

    # Unsafe boundary -> bank untouched
    ok, _, reason = propose_and_commit_belief(b0, reg, bank, decoder_mode="correlated_bp", safe_boundary=False)
    assert ok is False and bank.active_structured.checksum == w0.checksum
    assert reason in ("unsafe_boundary", "below_min_meaningful_delta")

    # Low confidence -> bank untouched
    b_low = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.1), p_z_single=np.full(9, 0.1),
        p_xx_pair={}, p_zz_pair={}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=1, confidence=0.05, validity={},
    )
    ok_l, _, r_l = propose_and_commit_belief(b_low, reg, bank, decoder_mode="correlated_bp", min_confidence=0.35)
    assert ok_l is False and r_l == "below_confidence_gate"
    assert bank.active_structured.checksum == w0.checksum
