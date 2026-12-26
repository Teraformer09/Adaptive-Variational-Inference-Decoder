"""Tests for change-point detection (TMP-05) on synthetic step/burst series and burst scenario data."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test
from scripts.avid_dq.wp1_covariance import acf_pacf_and_temporal_suite


def test_changepoint_localization_on_synthetic_burst_and_step() -> None:
    rng = np.random.default_rng(17)
    step = np.concatenate([rng.normal(0.1, 0.01, size=12), rng.normal(0.5, 0.01, size=12)])
    res_step = acf_pacf_and_temporal_suite(step, step, max_lag=4)
    assert abs(res_step["tmp05_best_1cp"]["index"] - 12) <= 1

    burst = np.concatenate([rng.normal(0.1, 0.01, size=6), rng.normal(0.6, 0.01, size=6), rng.normal(0.1, 0.01, size=8)])
    res_burst = acf_pacf_and_temporal_suite(burst, burst, max_lag=4)
    assert abs(res_burst["tmp05_best_2cp"]["t1"] - 6) <= 1
    assert abs(res_burst["tmp05_best_2cp"]["t2"] - 12) <= 1


def test_burst_scenario_changepoint_window_detected() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp1_dir"] / "results" / "wp1_covariance_summary.json").read_text(encoding="utf-8"))
    burst_cp = summary["temporal_by_scenario"]["burst"]["tmp05_best_2cp"]
    assert 1 <= burst_cp["t1"] < burst_cp["t2"]
    assert burst_cp["sse"] < summary["temporal_by_scenario"]["burst"]["tmp05_sse_full"]
