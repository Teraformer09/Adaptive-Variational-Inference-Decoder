"""Phase 9 system test (T94): Decoder fast-path determinism, bounds & shadow-bank integrity."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from decoder.xz_decoder_fusion import decode_xz_fusion
from simulation.reference.code_model.code_registry import load_code_profile


def test_decoder_fast_path_deterministic_and_shadow_bank_atomic():
    prof = load_code_profile(3)
    w = probs_to_q7_8_vector(np.full(prof.n_data, 0.015))
    sx = np.array([1, 0, 0, 0], dtype=np.uint8)
    sz = np.array([0, 1, 0, 0], dtype=np.uint8)

    r1 = decode_xz_fusion(prof, sx, sz, w, w, max_iter=5)
    r2 = decode_xz_fusion(prof, sx, sz, w, w, max_iter=5)
    assert r1.keys() == r2.keys()
    for k in r1:
        if isinstance(r1[k], np.ndarray):
            assert np.array_equal(r1[k], r2[k])
        else:
            assert r1[k] == r2[k]
    assert r1["flip_logical_x"] in (0, 1)
    assert r1["flip_logical_z"] in (0, 1)

    bank = ShadowBankManager(w)
    # Invalid NaN/out-of-range or low confidence must NOT mutate active bank.
    ok_low = bank.stage_and_commit(w + 10, confidence=0.10, min_confidence=0.35, safe_boundary=True)
    assert ok_low is False
    assert np.array_equal(bank.active_weights, w)

    ok_hi = bank.stage_and_commit(w + 16, confidence=0.80, min_confidence=0.35, safe_boundary=True)
    assert ok_hi is True
    assert np.array_equal(bank.active_weights, w + 16)
    assert bank.epoch == 1
