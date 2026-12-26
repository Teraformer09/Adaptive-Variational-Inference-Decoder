"""Tests for per-scenario binomial overdispersion phi and trajectory ICC consistency."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_overdispersion_and_scenario_icc() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp3_dir"] / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    by_sc = summary["variance_decomposition"]["var07_by_scenario"]
    for sc in ("stationary", "correlated", "burst", "drifting"):
        assert sc in by_sc
        assert by_sc[sc]["binomial_overdispersion_phi"] > 0.0
        assert 0.0 <= by_sc[sc]["epoch_ler_icc"]["icc"] <= 1.0
        assert 0.0 <= by_sc[sc]["shot_logical_icc"]["icc"] <= 1.0
