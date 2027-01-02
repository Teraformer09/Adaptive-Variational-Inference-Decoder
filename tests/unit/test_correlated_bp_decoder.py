"""V4.2 unit test: Correlated BP agrees with standard BP when pair_probs empty & responds when set."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import belief_to_decoder_weights
from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.estimation.noise_belief import NoiseBelief
from decoder.bp_decoder import decode_bp
from simulation.reference.code_model.code_registry import load_code_profile


def test_correlated_bp_independent_limit_matches_standard_bp():
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)
    b = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.02), p_z_single=np.full(9, 0.02),
        p_xx_pair={}, p_zz_pair={}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.9, validity={},
    )
    w_std = belief_to_decoder_weights(b, reg, decoder_mode="standard_bp")
    w_cor = belief_to_decoder_weights(b, reg, decoder_mode="correlated_bp")

    # Single-qubit Z error on qubit 4
    err = np.zeros(9, dtype=np.uint8)
    err[4] = 1
    syn = (prof.code.Hx @ err) % 2
    r_std = decode_bp(prof.code.Hx, syn, w_std, channel="Z", decoder_mode="standard_bp", registry=reg, max_iter=8)
    r_cor = decode_bp(prof.code.Hx, syn, w_cor, channel="Z", decoder_mode="correlated_bp", registry=reg, max_iter=8)
    assert r_std["converged"] is True and r_cor["converged"] is True
    assert np.array_equal(r_std["estimate"], r_cor["estimate"])
    assert r_cor["numerical_ok"] is True


def test_correlated_bp_decodes_pair_syndrome_cleanly():
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)
    u, v = reg.pairs[0]
    err = np.zeros(9, dtype=np.uint8)
    err[u] = 1
    err[v] = 1
    syn = (prof.code.Hx @ err) % 2

    b = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.005), p_z_single=np.full(9, 0.005),
        p_xx_pair={}, p_zz_pair={(u, v): 0.25}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.95, validity={},
    )
    w = belief_to_decoder_weights(b, reg, decoder_mode="correlated_bp")
    res = decode_bp(prof.code.Hx, syn, w, channel="Z", decoder_mode="correlated_bp", registry=reg, max_iter=12)
    assert res["numerical_ok"] is True
    assert np.array_equal((prof.code.Hx @ res["estimate"]) % 2, syn)
