"""Tests verifying structural Rothenberg FIM combined with practical Raue profile likelihood."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_identifiability_diagnostics_csv_combines_rothenberg_and_raue() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    rows = list(csv.DictReader((ctx["wp3_dir"] / "results" / "identifiability_diagnostics.csv").open(encoding="utf-8")))
    assert len(rows) == 21
    scanned = [r for r in rows if r["profile_classification"] != "not_scanned"]
    assert len(scanned) == 6
    valid_cls = {"practically_identifiable", "one_sided_weakly_identifiable", "structurally_flat_gauge_non_identifiable"}
    assert all(r["profile_classification"] in valid_cls for r in scanned)
