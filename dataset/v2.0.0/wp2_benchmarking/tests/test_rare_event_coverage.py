"""Tests for rare-event coverage (weight >= 2, readout dropouts, ambiguity) and Wilson 95% CIs."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test
from scripts.avid_dq.wp2_benchmarking import wilson_ci


def test_wilson_ci_formula_and_coverage_csv() -> None:
    p, lo, hi = wilson_ci(0, 100)
    assert p == 0.0 and 0.0 == lo < hi < 0.05
    p2, lo2, hi2 = wilson_ci(50, 100)
    assert abs(p2 - 0.5) < 1e-12 and lo2 < 0.5 < hi2

    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    rows = list(csv.DictReader((ctx["wp2_dir"] / "results" / "coverage_and_calibration.csv").open(encoding="utf-8")))
    assert len(rows) == 12
    for r in rows:
        rt = float(r["rate"])
        assert 0.0 <= float(r["wilson_ci95_lo"]) <= rt <= float(r["wilson_ci95_hi"]) <= 1.0
        assert int(r["count"]) > 0 or r["event"] == "ambiguous_syndrome_z"
