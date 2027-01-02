"""Independent Timestamped Control Feature Extractor (AVID V4.2).

Extracts commanded/delivered deviations, pulse overlap, spectator exposure,
declared ZZ/XX/XZ coupling estimates (only when present — never invented!),
temporal autocorrelation, and burst activity with explicit validity masks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class ControlFeatures:
    round_index: int
    n_ops: float
    n_2q_ops: float
    overlap_fraction: float
    mean_duration_s: float
    delivered_cmd_ratio: float
    cmd_delivery_deviation: float
    spectator_exposure: float
    zz_est_hz: float
    xx_est_hz: float
    xz_est_hz: float
    temporal_autocorr: float
    burst_activity: float
    validity: Dict[str, bool]

    def as_vector(self) -> np.ndarray:
        return np.array(
            [
                self.n_ops,
                self.n_2q_ops,
                self.overlap_fraction,
                self.mean_duration_s,
                self.delivered_cmd_ratio,
                self.cmd_delivery_deviation,
                self.spectator_exposure,
                self.zz_est_hz,
                self.xx_est_hz,
                self.xz_est_hz,
                self.temporal_autocorr,
                self.burst_activity,
            ],
            dtype=np.float64,
        )


def extract_control_features_v4_2(
    ctrl_round: Optional[Mapping[str, object]],
    *,
    round_index: int = 0,
    history_ratios: Optional[Sequence[float]] = None,
) -> ControlFeatures:
    """Extract independent control features without accessing syndrome data."""
    if not ctrl_round:
        return ControlFeatures(
            round_index=int(round_index),
            n_ops=0.0,
            n_2q_ops=0.0,
            overlap_fraction=0.0,
            mean_duration_s=0.0,
            delivered_cmd_ratio=1.0,
            cmd_delivery_deviation=0.0,
            spectator_exposure=0.0,
            zz_est_hz=0.0,
            xx_est_hz=0.0,
            xz_est_hz=0.0,
            temporal_autocorr=0.0,
            burst_activity=0.0,
            validity={
                "telemetry_present": False,
                "coupling_zz_present": False,
                "coupling_xx_present": False,
                "coupling_xz_present": False,
                "spectator_present": False,
            },
        )

    n_ops = float(ctrl_round.get("n_ops", 0.0))
    n_2q = float(ctrl_round.get("n_2q_ops", 0.0))
    n_ov = float(ctrl_round.get("n_overlapping_ops", 0.0))
    if n_ops < 0.0 or n_2q < 0.0 or n_ov < 0.0:
        raise ValueError("Operation counts in control telemetry must be non-negative")
    ov_frac = float(np.clip(n_ov / n_ops, 0.0, 1.0)) if n_ops > 0.0 else 0.0
    mean_dur = float(ctrl_round.get("mean_duration_s", 0.0))
    if mean_dur < 0.0 or not np.isfinite(mean_dur):
        raise ValueError(f"Invalid mean_duration_s={mean_dur!r}")
    ratio = float(ctrl_round.get("mean_delivered_cmd_ratio", 1.0))
    if not np.isfinite(ratio) or ratio < 0.0:
        raise ValueError(f"Invalid mean_delivered_cmd_ratio={ratio!r}")
    dev = abs(ratio - 1.0)

    has_spec = "spectator_exposure" in ctrl_round
    spec_exp = float(ctrl_round["spectator_exposure"]) if has_spec else 0.0
    has_zz = "zz_est_hz" in ctrl_round
    has_xx = "xx_est_hz" in ctrl_round
    has_xz = "xz_est_hz" in ctrl_round
    zz = float(ctrl_round["zz_est_hz"]) if has_zz else 0.0
    xx = float(ctrl_round["xx_est_hz"]) if has_xx else 0.0
    xz = float(ctrl_round["xz_est_hz"]) if has_xz else 0.0

    # Lag-1 autocorrelation of deviation series when history is provided.
    autocorr = 0.0
    burst_act = 0.0
    if history_ratios is not None and len(history_ratios) >= 3:
        arr = np.asarray(history_ratios, dtype=np.float64)
        centered = arr - arr.mean()
        denom = float(np.dot(centered, centered))
        if denom > 1e-12:
            autocorr = float(np.clip(np.dot(centered[:-1], centered[1:]) / denom, -1.0, 1.0))
        std = float(arr.std())
        burst_act = float(max(0.0, (abs(ratio - arr.mean()) - 2.0 * std) / (std + 1e-6))) if std > 0 else 0.0

    return ControlFeatures(
        round_index=int(round_index),
        n_ops=n_ops,
        n_2q_ops=n_2q,
        overlap_fraction=ov_frac,
        mean_duration_s=mean_dur,
        delivered_cmd_ratio=ratio,
        cmd_delivery_deviation=dev,
        spectator_exposure=spec_exp,
        zz_est_hz=zz,
        xx_est_hz=xx,
        xz_est_hz=xz,
        temporal_autocorr=autocorr,
        burst_activity=burst_act,
        validity={
            "telemetry_present": True,
            "coupling_zz_present": has_zz,
            "coupling_xx_present": has_xx,
            "coupling_xz_present": has_xz,
            "spectator_present": has_spec,
        },
    )


def extract_control_sequence(
    control_by_round: Optional[Mapping[int, Optional[Mapping[str, object]]]],
    rounds: int,
) -> List[ControlFeatures]:
    out: List[ControlFeatures] = []
    hist: List[float] = []
    for r in range(int(rounds)):
        cr = control_by_round.get(r) if control_by_round is not None else None
        if cr and "mean_delivered_cmd_ratio" in cr:
            hist.append(float(cr["mean_delivered_cmd_ratio"]))
        out.append(extract_control_features_v4_2(cr, round_index=r, history_ratios=hist))
    return out
