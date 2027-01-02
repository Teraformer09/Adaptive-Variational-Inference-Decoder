"""T63 — Integration: candidate weights -> shadow bank -> atomic commit -> BP decoder."""

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from decoder.xz_decoder_fusion import decode_xz_fusion
from simulation.reference.code_model.code_registry import load_code_profile


def test_adaptation_to_decoder_atomic_commit_and_failure_preservation() -> None:
    p = load_code_profile(3)
    w0 = probs_to_q7_8_vector(np.full(9, 0.01))
    sb = ShadowBankManager(w0)
    # Injected NaN candidate must leave active bank untouched and decodable
    assert sb.stage_and_commit(np.full(9, np.nan), confidence=0.9) is False
    assert np.array_equal(sb.active_weights, w0)
    out = decode_xz_fusion(p, p.code.Hx[:, 4], p.code.Hz[:, 4], sb.active_weights, sb.active_weights)
    assert out["converged_x"] is True and out["converged_z"] is True
