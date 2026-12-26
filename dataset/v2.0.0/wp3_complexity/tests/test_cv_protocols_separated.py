"""Tests verifying Grouped, Nested, and LOSO CV strategies remain strictly separated."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_separated_cv_protocols_csv_and_json() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    wp3_dir = ctx["wp3_dir"]
    summary = json.loads((wp3_dir / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    cv = summary["dof_and_sample_sufficiency"]["cv_strategies_separated"]

    assert "not averaged together" in cv["protocol_note"].lower()
    assert len(cv["grouped_4fold_trajectory_cv_rmse_by_lambda"]) == 4
    assert cv["nested_cv_outer_rmse_mean"] > 0.0
    assert set(cv["leave_one_scenario_out_rmse"].keys()) == {"stationary", "correlated", "burst", "drifting"}

    rows = list(csv.DictReader((wp3_dir / "results" / "regime_drift_and_cv.csv").open(encoding="utf-8")))
    assert {r["protocol"] for r in rows} == {"grouped_trajectory_cv", "nested_cv", "loso_cv"}
    assert all(float(r["rmse"]) > 0.0 for r in rows)
