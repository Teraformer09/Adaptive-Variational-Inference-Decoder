"""Tests verifying WP2 power & separated Kish vs Geyer ESS reporting."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_power_and_separated_ess_wp2() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    pe = json.loads((ctx["wp2_dir"] / "results" / "power_and_ess_summary.json").read_text(encoding="utf-8"))
    n_shots = ctx["expected_trajectories"] * ctx["expected_rounds"]

    assert pe["n_trajectories_total"] == ctx["expected_trajectories"]
    assert 0.0 < pe["kish_ess_shots"] <= float(n_shots)
    assert 0.0 < pe["geyer_ess_shots"] <= float(n_shots) * 1.01
    assert 0.0 < pe["mde_overall_power90"] < pe["mde_per_scenario_power80"]
    assert "kish" in pe["ess_policy_note"].lower() and "geyer" in pe["ess_policy_note"].lower()
