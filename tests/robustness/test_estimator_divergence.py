"""Phase 10 robustness test (T112): Invalid/NaN candidate weights rejected by safety checks."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.adaptation_safety import validate_candidate_weights
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager


def test_estimator_divergence_or_nan_prevents_commit():
    init = np.full(9, 1024, dtype=np.int32)
    bank = ShadowBankManager(init)

    ok_low, _ = validate_candidate_weights(init + 100, confidence=0.05, min_confidence=0.35)
    assert ok_low is False

    bad_oob = np.full(9, 100000, dtype=np.int32)
    committed = bank.stage_and_commit(bad_oob, confidence=0.95, min_confidence=0.35, safe_boundary=True)
    assert committed is False
    assert np.array_equal(bank.active_weights, init)
    assert bank.epoch == 0
