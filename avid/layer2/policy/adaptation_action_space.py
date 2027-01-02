"""Bounded Strategy Adaptation Action Space (AVID V4 — Layer 2C)."""

ACTIONS = (
    "a_S_single_emphasis",
    "a_P_pair_emphasis",
    "a_M_mixed_model",
    "a_H_conservative_hold",
    "a_B_burst_response",
)

ACTION_TO_ID = {a: i for i, a in enumerate(ACTIONS)}
N_ACTIONS = len(ACTIONS)

Q_BASELINE_ACTIONS = ("a_S", "a_P", "a_M")
Q_BASELINE_TO_REGIME = {"a_S": "R_S", "a_P": "R_P", "a_M": "R_B"}
