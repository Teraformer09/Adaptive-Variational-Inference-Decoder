"""Fixed schema, operational feature extraction, and anti-leakage guards for the 5-stage verifier reward."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple
import numpy as np

NODE_NAMES: Tuple[str, ...] = (
    "performance",
    "stability",
    "overhead",
    "generalisation",
    "regime_robustness",
)
NUM_NODES = len(NODE_NAMES)

FEATURE_NAMES: Tuple[str, ...] = (
    "risk_before",
    "risk_after",
    "risk_delta",
    "risk_confidence",
    "switch_rate",
    "missed_adaptation",
    "commit_valid",
    "calibration_cost",
    "inference_cost",
    "commit_cost",
    "generalisation_gap",
    "stationary_score",
    "correlated_score",
    "burst_score",
    "drift_score",
    "observation_valid",
)
FEATURE_DIM = len(FEATURE_NAMES)
FEATURE_INDEX = {name: idx for idx, name in enumerate(FEATURE_NAMES)}

RELATIONS: Tuple[str, ...] = (
    "dependency",
    "consistency",
    "temporal",
    "causal_action",
)
NUM_RELATIONS = len(RELATIONS)

# Keys strictly forbidden from entering the operational verifier reward processor
REJECTED_TRUTH_KEYS = frozenset(
    {
        "ground_truth_ler",
        "heldout_ler",
        "heldout_ground_truth_ler",
        "true_ler",
        "true_theta_z",
        "true_theta_z_21",
        "true_theta_x",
        "true_errors",
        "err_z",
        "err_x",
        "logical_error_ground_truth",
        "oracle_action",
    }
)

CANONICAL_REGIMES: Tuple[str, ...] = (
    "gaussian_stationary",
    "ou_drift",
    "zz_crosstalk",
    "tls_telegraph",
    "nonstationary_burst",
)


def assert_no_truth_leak(telemetry: Mapping[str, Any]) -> None:
    """Fail closed if any ground-truth / held-out key is passed into the operational verifier."""
    bad = sorted(k for k in telemetry.keys() if k in REJECTED_TRUTH_KEYS)
    if bad:
        raise ValueError(f"Operational verifier rejected forbidden ground-truth fields: {bad}")


@dataclass(frozen=True)
class VerifierObservation:
    """Single batched verifier observation with explicit node & feature validity masks."""
    features: np.ndarray      # [B, N, F], float64
    node_mask: np.ndarray     # [B, N], bool (True = valid)
    feat_mask: np.ndarray     # [B, N, F], bool (True = valid measurement)
    verifier_type: np.ndarray # [B, N], int64 in [0, N-1]
    regime_vec: np.ndarray    # [B, 5], float64 non-negative summing <= 1


def build_operational_verifier_obs(
    *,
    risk_before: float,
    risk_after: float,
    risk_confidence: float,
    switch_rate: float,
    missed_adaptation: float,
    commit_valid: float,
    cal_time_us: float,
    infer_time_us: float,
    commit_time_us: float,
    budget_us: float = 10_000.0,
    generalisation_gap: Optional[float] = None,
    regime_scores: Optional[Mapping[str, float]] = None,
    regime_vec: Optional[np.ndarray] = None,
    extra_telemetry: Optional[Mapping[str, Any]] = None,
) -> VerifierObservation:
    """Build a [1, 5, 16] operational VerifierObservation without any ground-truth LER fields.

    Missing episode-level metrics (e.g., generalisation_gap during single-shot deployment)
    are explicitly masked via node_mask / feat_mask rather than silently treated as zero.
    """
    if extra_telemetry is not None:
        assert_no_truth_leak(extra_telemetry)

    b_us = max(float(budget_us), 1.0)
    r_before = float(risk_before)
    r_after = float(risk_after)
    r_delta = r_before - r_after
    r_conf = float(np.clip(risk_confidence, 0.0, 1.0))
    sw = float(np.clip(switch_rate, 0.0, 1.0))
    missed = float(np.clip(missed_adaptation, 0.0, 1.0))
    c_valid = float(np.clip(commit_valid, 0.0, 1.0))
    c_cal = float(np.clip(cal_time_us / b_us, 0.0, 5.0))
    c_inf = float(np.clip(infer_time_us / b_us, 0.0, 5.0))
    c_com = float(np.clip(commit_time_us / b_us, 0.0, 5.0))

    has_gen = generalisation_gap is not None
    gen_val = float(generalisation_gap) if has_gen else 0.0

    rs = regime_scores or {}
    has_reg = bool(rs)
    s_stat = float(rs.get("stationary", 0.0))
    s_corr = float(rs.get("correlated", 0.0))
    s_burst = float(rs.get("burst", 0.0))
    s_drift = float(rs.get("drift", 0.0))

    feats = np.zeros((1, NUM_NODES, FEATURE_DIM), dtype=np.float64)
    fmask = np.zeros((1, NUM_NODES, FEATURE_DIM), dtype=bool)
    nmask = np.ones((1, NUM_NODES), dtype=bool)

    def _set(node: int, name: str, val: float, valid: bool = True) -> None:
        j = FEATURE_INDEX[name]
        feats[0, node, j] = val if valid else 0.0
        fmask[0, node, j] = valid

    # Node 0: Logical-performance (operational risk proxy only)
    _set(0, "risk_before", r_before)
    _set(0, "risk_after", r_after)
    _set(0, "risk_delta", r_delta)
    _set(0, "risk_confidence", r_conf)
    _set(0, "commit_valid", c_valid)
    _set(0, "observation_valid", 1.0)

    # Node 1: Adaptation stability
    _set(1, "switch_rate", sw)
    _set(1, "missed_adaptation", missed)
    _set(1, "commit_valid", c_valid)
    _set(1, "risk_delta", r_delta)
    _set(1, "observation_valid", 1.0)

    # Node 2: Computational overhead
    _set(2, "calibration_cost", c_cal)
    _set(2, "inference_cost", c_inf)
    _set(2, "commit_cost", c_com)
    _set(2, "commit_valid", c_valid)
    _set(2, "observation_valid", 1.0)

    # Node 3: Generalisation (masked out online when unavailable)
    nmask[0, 3] = has_gen
    _set(3, "generalisation_gap", gen_val, valid=has_gen)
    _set(3, "risk_confidence", r_conf, valid=has_gen)
    _set(3, "observation_valid", 1.0 if has_gen else 0.0, valid=True)

    # Node 4: Noise-regime robustness (masked when rolling regime scores are absent)
    nmask[0, 4] = has_reg
    _set(4, "stationary_score", s_stat, valid=has_reg)
    _set(4, "correlated_score", s_corr, valid=has_reg)
    _set(4, "burst_score", s_burst, valid=has_reg)
    _set(4, "drift_score", s_drift, valid=has_reg)
    _set(4, "observation_valid", 1.0 if has_reg else 0.0, valid=True)

    if regime_vec is None:
        rv = np.zeros((1, 5), dtype=np.float64)
        rv[0, 0] = 1.0
    else:
        rv = np.asarray(regime_vec, dtype=np.float64).reshape(1, 5)
    vtype = np.arange(NUM_NODES, dtype=np.int64).reshape(1, NUM_NODES)
    return VerifierObservation(
        features=feats,
        node_mask=nmask,
        feat_mask=fmask,
        verifier_type=vtype,
        regime_vec=rv,
    )
