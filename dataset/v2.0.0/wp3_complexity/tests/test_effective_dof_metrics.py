"""Tests verifying algebraic rank, Roy-Vetterli entropy rank, and participation ratio."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_effective_dof_ordering_and_csv() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    wp3_dir = ctx["wp3_dir"]
    summary = json.loads((wp3_dir / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    dof = summary["dof_and_sample_sufficiency"]

    r_alg = dof["dof01_algebraic_rank_obs82"]
    r_ent = dof["dof02_entropy_effective_rank_obs82"]
    r_pr = dof["dof02_participation_ratio_obs82"]
    assert 1.0 < r_pr <= r_ent + 1e-6
    assert r_ent <= r_alg + 1e-6

    rows = list(csv.DictReader((wp3_dir / "results" / "effective_dof_summary.csv").open(encoding="utf-8")))
    assert len(rows) == 11
