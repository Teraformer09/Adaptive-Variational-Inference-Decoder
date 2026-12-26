"""Tests verifying empirical learning curves across trajectory sample budgets."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_learning_curve_csv_monotonic_budget_and_finite_rmse() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    rows = list(csv.DictReader((ctx["wp3_dir"] / "results" / "learning_curve.csv").open(encoding="utf-8")))
    assert len(rows) >= 1
    budgets = [int(r["train_trajectories"]) for r in rows]
    assert budgets == sorted(budgets)
    for r in rows:
        tr = float(r["train_rmse"])
        te = float(r["test_rmse"])
        gap = float(r["generalization_gap"])
        assert np.isfinite(tr) and tr >= 0.0
        assert np.isfinite(te) and te >= 0.0
        assert abs((te - tr) - gap) < 1e-5
