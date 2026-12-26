"""Tests verifying non-predetermined evidence matrix policy and full [R1]..[R26] references."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_no_predetermined_models_and_full_r1_to_r26_bibliography() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp3_dir"] / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    assert summary["predetermined_models_allowed"] is False
    assert len(summary["candidate_rankings"]) == 4

    rows = list(csv.DictReader((ctx["wp3_dir"] / "results" / "evidence_matrix.csv").open(encoding="utf-8")))
    assert len(rows) >= 5

    proto_txt = (ctx["dataset_root"] / "reports" / "AVID_DQ_PROTOCOL_AND_CORRECTIONS.md").read_text(encoding="utf-8")
    for idx in range(1, 27):
        assert f"[R{idx}]" in proto_txt, f"Missing bibliography anchor [R{idx}]"
