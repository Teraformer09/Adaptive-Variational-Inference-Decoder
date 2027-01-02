"""V4.2 unit test: Structured shadow-bank atomic commit, hash guard & rollback."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import belief_to_decoder_weights
from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_belief import NoiseBelief
from simulation.reference.code_model.code_registry import load_code_profile


def test_shadow_bank_structured_commit_rejection_and_rollback():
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

    pz1 = np.full(9, 0.01)
    pz1[3] = 0.12
    b1 = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.01), p_z_single=pz1,
        p_xx_pair={}, p_zz_pair={reg.pairs[0]: 0.05}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=1, confidence=0.9, validity={},
    )
    w1 = belief_to_decoder_weights(b1, reg, decoder_mode="correlated_bp")

    # Profile mismatch must reject without mutating bank
    assert bank.stage_and_commit_structured(w1, expected_profile_hash="badhash1234", confidence=0.9) is False
    assert bank.epoch == 0 and bank.active_structured.checksum == w0.checksum

    # Valid commit swaps atomically
    assert bank.stage_and_commit_structured(w1, expected_profile_hash=prof.profile_hash, confidence=0.9) is True
    assert bank.epoch == 1 and bank.active_structured.checksum == w1.checksum

    # Rollback restores previous valid bank cleanly
    assert bank.rollback_to_previous() is True
    assert bank.active_structured.checksum == w0.checksum
