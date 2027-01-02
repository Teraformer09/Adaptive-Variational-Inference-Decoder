"""Phase 10 robustness test (T114): Unsafe boundary/low confidence preserves active weights & logs recovery."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager


def test_safe_fallback_preserves_active_weights_and_audits():
    init = np.full(9, 1200, dtype=np.int32)
    bank = ShadowBankManager(init)

    assert bank.stage_and_commit(init + 200, confidence=0.9, min_confidence=0.35, safe_boundary=False) is False
    assert np.array_equal(bank.active_weights, init)

    assert bank.stage_and_commit(init + 200, confidence=0.1, min_confidence=0.35, safe_boundary=True) is False
    assert np.array_equal(bank.active_weights, init)

    assert bank.stage_and_commit(init + 64, confidence=0.85, min_confidence=0.35, safe_boundary=True) is True
    assert np.array_equal(bank.active_weights, init + 64)
    assert len(bank.commit_log) == 3
    assert bank.commit_log[0]["committed"] is False
    assert bank.commit_log[1]["committed"] is False
    assert bank.commit_log[2]["committed"] is True
