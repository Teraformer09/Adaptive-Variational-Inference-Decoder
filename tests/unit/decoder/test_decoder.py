"""T53 — Unit tests for bp_decoder, xz_decoder_fusion & decoder_weight_interface."""

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from decoder.bp_decoder import decode_min_sum_bp
from decoder.decoder_weight_interface import q7_8_to_float_llr
from decoder.xz_decoder_fusion import decode_xz_fusion
from simulation.reference.code_model.code_registry import load_code_profile


def test_bp_decoder_and_xz_fusion_d3_and_d5() -> None:
    assert np.isclose(q7_8_to_float_llr(np.array([256]))[0], 1.0)
    for d, q in ((3, 4), (5, 12)):
        p = load_code_profile(d)
        w = probs_to_q7_8_vector(np.full(p.n_data, 0.02))
        sx = p.code.Hx[:, q]
        sz = p.code.Hz[:, q]
        cz, okx = decode_min_sum_bp(p.code.Hx, sx, w)
        assert okx is True and np.array_equal((p.code.Hx @ cz) % 2, sx)
        fused = decode_xz_fusion(p, sx, sz, w, w)
        assert fused["converged_x"] is True and fused["converged_z"] is True
