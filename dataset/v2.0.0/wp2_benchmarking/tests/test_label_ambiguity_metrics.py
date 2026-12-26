"""Tests for LAB-01..LAB-08 label ambiguity metrics and conditional entropy bounds."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_label_ambiguity_entropy_inequality_and_rates() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    wp2_dir = ctx["wp2_dir"]
    rows = {r["scenario"]: r for r in csv.DictReader((wp2_dir / "results" / "label_ambiguity_summary.csv").open(encoding="utf-8"))}
    assert set(rows.keys()) == {"stationary", "correlated", "burst", "drifting"}

    for sc, rec in rows.items():
        hl = float(rec["lab03_logical_entropy_bits"])
        hls = float(rec["lab04_conditional_entropy_emp_bits"])
        assert 0.0 < hls <= hl + 1e-6 <= 1.0001
        assert 0.0 <= float(rec["lab07_ambiguous_syndrome_fraction"]) <= 1.0

    # Non-stationary/correlated regimes have higher logical ambiguity than quiet stationary baseline
    assert float(rows["burst"]["lab04_conditional_entropy_emp_bits"]) > float(rows["stationary"]["lab04_conditional_entropy_emp_bits"])

    curve_rows = list(csv.DictReader((wp2_dir / "results" / "posterior_ambiguity_curve.csv").open(encoding="utf-8")))
    assert len(curve_rows) == 10
    assert sum(int(r["count"]) for r in curve_rows) == ctx["expected_trajectories"] * ctx["expected_rounds"]
