"""Tests for hierarchical random-effects variance decomposition and Shrout-Fleiss ICC(1)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test
from scripts.avid_dq.wp3_complexity import icc_oneway_random


def test_icc_synthetic_extremes() -> None:
    # Constant groups separated across clusters -> ICC == 1.0
    pure_between = [np.full(10, float(k)) for k in range(5)]
    res_hi = icc_oneway_random(pure_between)
    assert abs(res_hi["icc"] - 1.0) < 1e-9

    # Identical distribution across groups -> low ICC near 0
    rng = np.random.default_rng(14)
    pure_within = [rng.normal(0.0, 1.0, size=50) for _ in range(10)]
    res_lo = icc_oneway_random(pure_within)
    assert 0.0 <= res_lo["icc"] < 0.15


def test_variance_decomposition_csv_ranges() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    rows = list(csv.DictReader((ctx["wp3_dir"] / "results" / "variance_decomposition.csv").open(encoding="utf-8")))
    assert {r["scope"] for r in rows} == {"overall", "stationary", "correlated", "burst", "drifting"}
    for r in rows:
        assert 0.0 <= float(r["epoch_icc1"]) <= 1.0
        assert 0.0 <= float(r["shot_icc1"]) <= 1.0
