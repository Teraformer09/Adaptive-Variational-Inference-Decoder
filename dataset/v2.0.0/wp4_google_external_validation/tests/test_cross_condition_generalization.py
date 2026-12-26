"""WP4 Test 5: Cross-condition generalization and bidirectional transfer verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WP4_DIR = Path(__file__).resolve().parents[1]


def test_wp4_policy_and_mapping_documents_exist() -> None:
    assert (WP4_DIR / "configs" / "google_dataset.yaml").is_file()
    assert (WP4_DIR / "configs" / "comparison_policy.yaml").is_file()
    assert (WP4_DIR / "reports" / "WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md").is_file()


def test_wp4_t5_committed_transfer_results_when_present() -> None:
    summary_p = WP4_DIR / "results" / "wp4_validation_summary.json"
    if not summary_p.is_file():
        return

    assert (WP4_DIR / "plots" / "fig_wp4_t5_cross_condition_transfer.png").stat().st_size > 10000
    assert (WP4_DIR / "logs" / "wp4_google_validation.log").is_file()
    assert (WP4_DIR / "reports" / "WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md").is_file()

    rows = list(csv.DictReader((WP4_DIR / "results" / "t5_cross_condition_generalization.csv").open(encoding="utf-8")))
    tasks = {r["transfer_task"] for r in rows}
    expected = {
        "google_d3_to_google_d5",
        "google_bZ_to_google_bX",
        "google_bX_to_google_bZ",
        "avid_dq_train_to_google_d3_test",
        "google_d3_train_to_avid_dq_test",
    }
    assert expected.issubset(tasks)
    for r in rows:
        assert 0.0 <= float(r["transfer_ler"]) <= 1.0
        assert 0.0 <= float(r["transfer_ece"]) <= 1.0
