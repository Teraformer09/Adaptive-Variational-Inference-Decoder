"""V4.2 unit test: Structured decoder weight projection & legacy compatibility."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import belief_to_decoder_weights, probs_to_q7_8_vector
from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.estimation.noise_belief import NoiseBelief
from simulation.reference.code_model.code_registry import load_code_profile


def test_spatial_beliefs_produce_distinct_weights_and_uniform_matches_legacy():
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)
    pair0 = reg.pairs[0]

    b_uniform = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.01), p_z_single=np.full(9, 0.01),
        p_xx_pair={}, p_zz_pair={}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.9, validity={},
    )
    w_u = belief_to_decoder_weights(b_uniform, reg, decoder_mode="standard_bp")
    legacy = probs_to_q7_8_vector(np.full(9, 0.01))
    assert np.array_equal(w_u.z_llr_q7_8, legacy)

    # Distinct spatial hotspot + pair factor
    pz = np.full(9, 0.01)
    pz[4] = 0.15
    b_hot = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.01), p_z_single=pz,
        p_xx_pair={}, p_zz_pair={pair0: 0.08}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=1, confidence=0.9, validity={},
    )
    w_corr = belief_to_decoder_weights(b_hot, reg, decoder_mode="correlated_bp")
    assert w_corr.mapping_fidelity == "exact"
    assert w_corr.z_llr_q7_8[4] < w_corr.z_llr_q7_8[0]
    assert pair0 in w_corr.pair_zz_probs
    assert w_corr.checksum != w_u.checksum

    # Marginal path folds pair rate into ONLY incident endpoints, leaving untouched qubits unchanged
    w_marg = belief_to_decoder_weights(b_hot, reg, decoder_mode="marginal_bp")
    assert w_marg.mapping_fidelity == "marginalised"
    assert w_marg.pair_zz_probs == {}
    u, v = pair0
    assert w_marg.z_probs[u] > b_hot.p_z_single[u]
    assert w_marg.z_probs[v] > b_hot.p_z_single[v]
    other = next(i for i in range(9) if i not in (u, v, 4))
    assert np.isclose(w_marg.z_probs[other], b_hot.p_z_single[other])
