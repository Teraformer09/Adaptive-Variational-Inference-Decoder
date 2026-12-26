"""Tests verifying Raue (2009) profile likelihood scans for practical identifiability."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_profile_likelihood_scans_csv() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    rows = list(csv.DictReader((ctx["wp3_dir"] / "results" / "profile_likelihood_scans.csv").open(encoding="utf-8")))
    assert len(rows) == 6 * 7  # 6 parameters x 7 grid points
    by_param = {}
    for r in rows:
        dc = float(r["delta_chi2"])
        assert dc >= 0.0
        by_param.setdefault(r["param_name"], []).append(dc)
    assert len(by_param) == 6
    # Every parameter curve should hit near minimum (<= 95% threshold) at interior or boundary grid point
    assert all(min(vals) < 10.0 for vals in by_param.values())
