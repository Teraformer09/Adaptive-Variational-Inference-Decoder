"""Tests for 16-state vs 32-state Jacobian SVD ranks and Fisher Information conditioning."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_parameter_sensitivity_and_jacobian_rank_boundary() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    wp3_dir = ctx["wp3_dir"]
    summary = json.loads((wp3_dir / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    pid = summary["parameter_identifiability"]

    assert 9 <= pid["par03_jacobian_rank_16state"] <= 16
    assert pid["par03_jacobian_rank_32state_calibrated"] > pid["par03_jacobian_rank_16state"]
    assert pid["par06_fim_condition_number_map_prior05"] < pid["par05_06_fim_condition_number_unregularized"]

    rows = list(csv.DictReader((wp3_dir / "results" / "parameter_sensitivity_fim.csv").open(encoding="utf-8")))
    assert len(rows) == 21
    assert all(float(r["jac_l2_norm"]) >= 0.0 for r in rows)
