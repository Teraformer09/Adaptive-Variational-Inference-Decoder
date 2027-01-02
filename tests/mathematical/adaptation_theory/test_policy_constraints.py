"""T34 — Policy constraints: valid action bounds, NaN/Inf weight rejection & confidence gate."""

import numpy as np

from avid.layer2.adaptation.adaptation_safety import validate_candidate_weights
from avid.layer2.policy.adaptation_action_space import ACTIONS, N_ACTIONS


def test_action_space_and_safety_constraints() -> None:
    assert N_ACTIONS == 5
    assert "a_H_conservative_hold" in ACTIONS
    ok, reason = validate_candidate_weights(np.array([100, 200], dtype=np.int32), confidence=0.8)
    assert ok is True and reason == "ok"
    assert validate_candidate_weights(np.array([np.nan, 100.0]), confidence=0.8)[0] is False
    assert validate_candidate_weights(np.array([40000, 0]), confidence=0.8)[0] is False
    assert validate_candidate_weights(np.array([100, 200]), confidence=0.1, min_confidence=0.35)[0] is False
