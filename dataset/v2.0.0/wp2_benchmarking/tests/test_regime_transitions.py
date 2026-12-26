"""Tests for regime transition metrics (TVD jumps and peak burst scores)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_regime_transition_metrics_csv() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    rows = {r["scenario"]: r for r in csv.DictReader((ctx["wp2_dir"] / "results" / "regime_transition_metrics.csv").open(encoding="utf-8"))}
    assert set(rows.keys()) == {"stationary", "correlated", "burst", "drifting"}
    for sc, rec in rows.items():
        assert 0.0 <= float(rec["mean_epoch_tvd_jump"]) <= float(rec["max_epoch_tvd_jump"]) <= 1.0
        assert float(rec["mean_peak_burst_score"]) >= 0.0
    assert float(rows["burst"]["mean_peak_burst_score"]) > float(rows["stationary"]["mean_peak_burst_score"])
