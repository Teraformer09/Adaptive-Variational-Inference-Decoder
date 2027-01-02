"""Feature Schema Constants for Typed Graph Observations (AVID V4)."""

NODE_FEATURE_NAMES = (
    "syndrome_rate_mean",
    "detection_event_rate",
    "gate_2q_density",
    "overlap_fraction",
    "delivered_cmd_ratio",
    "control_valid_mask",
)

EDGE_FEATURE_NAMES = (
    "is_tanner_x",
    "is_tanner_z",
    "overlap_control_score",
    "edge_valid_mask",
)
