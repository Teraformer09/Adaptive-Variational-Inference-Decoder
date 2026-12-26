"""Tests for 21-D parameter covariance, bias/RMSE, FIM spectrum, and theta_true vs theta_hat separation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_parameter_covariance_and_diagnostics_csv() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    wp1_dir = ctx["wp1_dir"]
    summary = json.loads((wp1_dir / "results" / "wp1_covariance_summary.json").read_text(encoding="utf-8"))
    pc = summary["parameter_covariance"]
    assert pc["param_dim"] == 21
    assert pc["jacobian_rank_gt_1e8"] >= 9
    assert pc["fim_rank_gt_1e8"] >= 9
    assert len(pc["mean_bias_21"]) == 21
    assert len(pc["mean_rmse_21"]) == 21
    assert all(lo <= hi for lo, hi in zip(pc["bias_boot_ci95_low_21"], pc["bias_boot_ci95_high_21"]))

    rows = list(csv.DictReader((wp1_dir / "results" / "parameter_diagnostics.csv").open(encoding="utf-8")))
    assert len(rows) == 21
    assert all(np.isfinite(float(r["mean_rmse"])) and float(r["mean_rmse"]) >= 0.0 for r in rows)
