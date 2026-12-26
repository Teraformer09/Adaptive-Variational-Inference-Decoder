"""Tests for WP2 integrity gates DQ-01..DQ-10."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_all_dq_integrity_gates_pass() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    audit = json.loads((ctx["wp2_dir"] / "results" / "integrity_audit.json").read_text(encoding="utf-8"))
    dq = audit["checks"]

    assert audit["truth_leakage_clean"] is True
    assert audit["trajectory_split_overlaps"] == 0
    assert audit["seed_split_overlaps"] == 0
    assert dq["DQ-01_schema_complete"] is True
    assert dq["DQ-02_missingness_dropouts"]["valid_both"] > 0
    assert dq["DQ-03_unique_record_ids"] is True
    assert dq["DQ-04_syndrome_ordering_100pct"] is True
    assert 0.5 < dq["DQ-05_oracle_label_agreement_rate"] <= 1.0
    assert dq["DQ-06_correction_equivalence_100pct"] is True
    assert dq["DQ-07_zero_ground_truth_leakage"] is True
    assert dq["DQ-08_seed_reproducibility"] is True
    assert dq["DQ-09_provenance_recorded"] is True
    assert dq["DQ-10_partition_trajectory_disjoint"] is True
