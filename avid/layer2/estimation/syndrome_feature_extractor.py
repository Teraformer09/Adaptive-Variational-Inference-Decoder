"""Spatial-Temporal Syndrome Feature Extractor (AVID V4.2).

Extracts per-check X and Z detection rates, spatial concentration, check-event
correlations, abrupt change/burst scores, and explicit validity masks without
ever converting missing rounds into zero-error observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np


@dataclass(frozen=True)
class SyndromeFeatures:
    n_rounds: int
    n_x_checks: int
    n_z_checks: int
    x_check_rates: np.ndarray       # shape (n_x_checks,)
    z_check_rates: np.ndarray       # shape (n_z_checks,)
    mean_x_det: float
    mean_z_det: float
    spatial_concentration_x: float  # max / (mean + eps)
    spatial_concentration_z: float
    mean_pair_corr_x: float
    mean_pair_corr_z: float
    burst_score: float
    temporal_drift_slope: float
    validity: Dict[str, bool]


def _pair_correlation_mean(mat: np.ndarray) -> float:
    """Mean off-diagonal Pearson correlation across check columns (shots x checks)."""
    if mat.shape[0] < 3 or mat.shape[1] < 2:
        return 0.0
    std = mat.std(axis=0)
    active = std > 1e-9
    if np.sum(active) < 2:
        return 0.0
    sub = mat[:, active]
    corr = np.corrcoef(sub, rowvar=False)
    if corr.ndim < 2:
        return 0.0
    iu = np.triu_indices(corr.shape[0], k=1)
    vals = corr[iu]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if vals.size else 0.0


def extract_syndrome_features_v4_2(
    syndrome_dict: Optional[Mapping[str, object]],
) -> SyndromeFeatures:
    if not syndrome_dict or "dX" not in syndrome_dict or "dZ" not in syndrome_dict:
        return SyndromeFeatures(
            n_rounds=0,
            n_x_checks=0,
            n_z_checks=0,
            x_check_rates=np.zeros(0, dtype=np.float64),
            z_check_rates=np.zeros(0, dtype=np.float64),
            mean_x_det=0.0,
            mean_z_det=0.0,
            spatial_concentration_x=0.0,
            spatial_concentration_z=0.0,
            mean_pair_corr_x=0.0,
            mean_pair_corr_z=0.0,
            burst_score=0.0,
            temporal_drift_slope=0.0,
            validity={"syndrome_present": False, "has_temporal_window": False},
        )

    dx = np.asarray(syndrome_dict["dX"], dtype=np.float64)
    dz = np.asarray(syndrome_dict["dZ"], dtype=np.float64)
    if dx.ndim != 3 or dz.ndim != 3:
        raise ValueError(f"Expected 3-D (shots, rounds, checks) arrays; got {dx.shape}, {dz.shape}")
    if not np.all(np.isfinite(dx)) or not np.all(np.isfinite(dz)):
        raise ValueError("Non-finite values detected in syndrome detection arrays")
    if dx.shape[1] == 0 or dz.shape[1] == 0:
        raise ValueError("Syndrome arrays must contain at least one round")

    # Apply valid_flags mask when provided (never treat invalid shots as zeros!).
    vf = syndrome_dict.get("valid_flags")
    if vf is not None:
        v_arr = np.asarray(vf, dtype=bool)
        if v_arr.ndim == 1 and v_arr.shape[0] == dx.shape[0] and np.any(v_arr):
            dx = dx[v_arr]
            dz = dz[v_arr]

    n_rounds = int(dx.shape[1])
    x_rates = dx.mean(axis=(0, 1))
    z_rates = dz.mean(axis=(0, 1))
    mx = float(x_rates.mean()) if x_rates.size else 0.0
    mz = float(z_rates.mean()) if z_rates.size else 0.0
    conc_x = float(x_rates.max() / (mx + 1e-6)) if x_rates.size else 0.0
    conc_z = float(z_rates.max() / (mz + 1e-6)) if z_rates.size else 0.0

    # Pool last round for spatial correlation snapshot
    px_corr = _pair_correlation_mean(dx[:, -1, :])
    pz_corr = _pair_correlation_mean(dz[:, -1, :])

    # Temporal mean per round for burst & drift
    round_means = 0.5 * (dx.mean(axis=(0, 2)) + dz.mean(axis=(0, 2)))
    if n_rounds >= 2:
        t = np.arange(n_rounds, dtype=np.float64)
        slope = float(np.polyfit(t, round_means, 1)[0])
        burst = float(max(0.0, round_means.max() - round_means.min()))
    else:
        slope = 0.0
        burst = 0.0

    return SyndromeFeatures(
        n_rounds=n_rounds,
        n_x_checks=int(dx.shape[2]),
        n_z_checks=int(dz.shape[2]),
        x_check_rates=x_rates,
        z_check_rates=z_rates,
        mean_x_det=mx,
        mean_z_det=mz,
        spatial_concentration_x=conc_x,
        spatial_concentration_z=conc_z,
        mean_pair_corr_x=px_corr,
        mean_pair_corr_z=pz_corr,
        burst_score=burst,
        temporal_drift_slope=slope,
        validity={"syndrome_present": True, "has_temporal_window": n_rounds >= 2},
    )
