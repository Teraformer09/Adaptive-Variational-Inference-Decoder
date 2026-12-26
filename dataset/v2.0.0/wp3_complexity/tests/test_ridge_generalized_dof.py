"""Tests verifying Ye (1998) generalized ridge degrees of freedom monotonicity."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_ridge_gdf_monotonically_decreases_with_lambda() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp3_dir"] / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    gdf = summary["dof_and_sample_sufficiency"]["dof04_ridge_effective_dof"]
    r_alg = summary["dof_and_sample_sufficiency"]["dof01_algebraic_rank_obs82"]

    vals = [gdf["lambda_0.1"], gdf["lambda_1.0"], gdf["lambda_10.0"], gdf["lambda_100.0"]]
    assert vals[0] >= vals[1] >= vals[2] >= vals[3] > 0.0
    assert vals[0] <= float(r_alg) + 1e-6
