"""Tests verifying Kish clustering ESS vs Geyer autocorrelation ESS distinction."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test
from scripts.avid_dq.wp3_complexity import geyer_autocorrelation_ess


def test_geyer_ess_decreases_under_strong_ar1_autocorrelation() -> None:
    rng = np.random.default_rng(33)
    iid_series = [rng.normal(size=200) for _ in range(4)]
    ar_series = []
    for _ in range(4):
        x = np.zeros(200)
        for t in range(1, 200):
            x[t] = 0.85 * x[t - 1] + 0.3 * rng.normal()
        ar_series.append(x)

    g_iid = geyer_autocorrelation_ess(iid_series)
    g_ar = geyer_autocorrelation_ess(ar_series)
    assert g_iid["efficiency_ratio"] > g_ar["efficiency_ratio"] * 2.0
    assert g_ar["mean_integrated_autocorr_time"] > 3.0


def test_kish_vs_geyer_ess_separated_in_summary() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp3_dir"] / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    dof = summary["dof_and_sample_sufficiency"]
    kish_ep = dof["ess_kish_design_effect"]["epoch_level"]["kish_ess"]
    geyer_ep = dof["ess_geyer_autocorrelation"]["epoch_ler"]["geyer_ess"]
    n_ep = dof["ess_kish_design_effect"]["epoch_level"]["N"]
    assert 0.0 < kish_ep <= float(n_ep)
    assert 0.0 < geyer_ep <= float(n_ep) * 1.01
    assert "clustering" in dof["ess_distinction_note"].lower() and "autocorrelation" in dof["ess_distinction_note"].lower()
