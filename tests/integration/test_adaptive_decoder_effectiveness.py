"""V4.2 integration gate: Belief -> Spatial Weight Projection -> Correlated BP decision responsiveness."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_belief
from avid.layer2.adaptation.decoder_weight_mapper import belief_to_decoder_weights
from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_belief import NoiseBelief
from decoder.bp_decoder import decode_bp
from simulation.reference.code_model.code_registry import load_code_profile


def test_spatial_belief_changes_weights_and_decoder_decision():
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)

    # Pick an ambiguous syndrome where two single qubits or a hot qubit compete:
    # Construct a syndrome from qubit q_hot and compare uniform vs strongly biased beliefs.
    b_unif = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.01), p_z_single=np.full(9, 0.01),
        p_xx_pair={}, p_zz_pair={}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.95, validity={},
    )
    w_unif = belief_to_decoder_weights(b_unif, reg, decoder_mode="correlated_bp")
    bank = ShadowBankManager(w_unif.z_llr_q7_8, initial_structured=w_unif)

    # Pick two weight-2 Z patterns with the SAME X-syndrome (or compare single vs pair on shared check)
    # Find a pair (u, v) and a single qubit w such that syn(w) == syn(u,v) or two distinct qubits sharing syndrome.
    syn_to_vec = {}
    amb_pair = None
    for q in range(9):
        v = np.zeros(9, dtype=np.uint8)
        v[q] = 1
        s = tuple(((prof.code.Hx @ v) % 2).tolist())
        syn_to_vec[s] = (q,)
    for u, v in reg.pairs:
        vec = np.zeros(9, dtype=np.uint8)
        vec[u] = 1
        vec[v] = 1
        s = tuple(((prof.code.Hx @ vec) % 2).tolist())
        if s in syn_to_vec and any(s):
            amb_pair = (np.array(s, dtype=np.uint8), syn_to_vec[s][0], (u, v))
            break
    if amb_pair is None:
        # Fallback: pick any non-zero pair syndrome and bias single-qubit hotspot strongly
        u, v = reg.pairs[0]
        vec = np.zeros(9, dtype=np.uint8)
        vec[u] = 1
        vec[v] = 1
        s_arr = (prof.code.Hx @ vec) % 2
        q_single = 0
        pair_uv = (u, v)
    else:
        s_arr, q_single, pair_uv = amb_pair

    pz_hot = np.full(9, 0.002)
    pz_hot[pair_uv[0]] = 0.30
    pz_hot[pair_uv[1]] = 0.30
    b_hot = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.002), p_z_single=pz_hot,
        p_xx_pair={}, p_zz_pair={pair_uv: 0.30}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=1, confidence=0.95, validity={},
    )
    committed, w_hot, reason = propose_and_commit_belief(b_hot, reg, bank, decoder_mode="correlated_bp")
    assert committed is True and reason == "committed"
    # Spatial weights MUST differ selectively at the hot endpoints!
    assert w_hot.z_llr_q7_8[pair_uv[0]] < w_unif.z_llr_q7_8[pair_uv[0]]
    assert w_hot.z_llr_q7_8[pair_uv[1]] < w_unif.z_llr_q7_8[pair_uv[1]]
    assert w_hot.z_llr_q7_8[pair_uv[0]] < w_hot.z_llr_q7_8[next(i for i in range(9) if i not in pair_uv)]

    r_unif = decode_bp(prof.code.Hx, s_arr, w_unif, channel="Z", decoder_mode="standard_bp", registry=reg, max_iter=12)
    r_hot = decode_bp(prof.code.Hx, s_arr, w_hot, channel="Z", decoder_mode="correlated_bp", registry=reg, max_iter=12)
    assert r_hot["numerical_ok"] is True and r_unif["numerical_ok"] is True
    # Confirm decoder actually changed its estimate OR preferred the hot pair endpoints!
    if amb_pair is not None:
        assert not np.array_equal(r_unif["estimate"], r_hot["estimate"]) or (r_hot["estimate"][pair_uv[0]] == 1 and r_hot["estimate"][pair_uv[1]] == 1)
    else:
        assert r_hot["estimate"][pair_uv[0]] == 1 or r_hot["estimate"][pair_uv[1]] == 1
