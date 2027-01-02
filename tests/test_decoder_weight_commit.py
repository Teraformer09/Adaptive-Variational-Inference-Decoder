"""V4 Test — Atomic shadow-bank commit safety & Min-Sum BP decoding."""

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from decoder.bp_decoder import decode_min_sum_bp
from simulation.reference.code_model.code_registry import load_code_profile


def test_shadow_bank_rejects_low_confidence_and_commits_atomically() -> None:
    w0 = probs_to_q7_8_vector(np.full(9, 0.01))
    sb = ShadowBankManager(w0)
    w1 = probs_to_q7_8_vector(np.full(9, 0.05))

    assert sb.stage_and_commit(w1, confidence=0.1, min_confidence=0.35) is False
    assert sb.epoch == 0 and np.array_equal(sb.active_weights, w0)

    assert sb.stage_and_commit(w1, confidence=0.9, min_confidence=0.35, safe_boundary=False) is False
    assert sb.epoch == 0

    assert sb.stage_and_commit(w1, confidence=0.9, min_confidence=0.35, safe_boundary=True) is True
    assert sb.epoch == 1 and np.array_equal(sb.active_weights, w1)


def test_min_sum_bp_recovers_single_fault_d3_and_d5() -> None:
    for d, q in ((3, 4), (5, 12)):
        p = load_code_profile(d)
        syn = p.code.Hx[:, q]
        w = probs_to_q7_8_vector(np.full(p.n_data, 0.02))
        est, ok = decode_min_sum_bp(p.code.Hx, syn, w, max_iter=5)
        assert ok is True
        assert np.array_equal((p.code.Hx @ est) % 2, syn)
