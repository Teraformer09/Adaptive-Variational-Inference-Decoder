"""Tests verifying exact 32-state Bayes error floor vs empirical static LER across scenarios."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_bayes_floor_table_and_headroom() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    rows = list(csv.DictReader((ctx["wp2_dir"] / "results" / "bayes_error_floor.csv").open(encoding="utf-8")))
    assert len(rows) >= 12
    for rec in rows:
        stat_ler = float(rec["empirical_static_ler_mean"])
        bayes_ler = float(rec["bayes_floor_ler_mean"])
        headroom = float(rec["adaptivity_headroom"])
        assert 0.0 <= bayes_ler <= 0.5
        assert 0.0 <= stat_ler <= 0.5
        assert abs((stat_ler - bayes_ler) - headroom) < 1e-5
