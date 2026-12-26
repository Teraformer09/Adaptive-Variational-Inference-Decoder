"""Tests verifying Cohen trajectory-level statistical power and minimal detectable effects."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_power_analysis_mde_bounds() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp3_dir"] / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    cp = summary["dof_and_sample_sufficiency"]["cohen_power_summary"]

    assert cp["independent_trajectories_total"] == ctx["expected_trajectories"]
    assert cp["between_traj_ler_sd_max"] >= cp["between_traj_ler_sd_mean"] >= 0.0
    assert 0.0 < cp["mde_overall_power90"]
    assert 0.0 < cp["mde_per_scenario_power80"]
    assert math.isfinite(cp["mde_overall_power90"])
