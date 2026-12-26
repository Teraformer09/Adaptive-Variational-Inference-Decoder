"""Tests for X/Z within-basis & cross-basis dependency reporting and causal caveats."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_xz_basis_dependencies_and_causal_caveat() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    summary = json.loads((ctx["wp1_dir"] / "results" / "wp1_covariance_summary.json").read_text(encoding="utf-8"))
    xz = summary["xz_dependency_by_scenario"]

    for sc in ("stationary", "correlated", "burst", "drifting"):
        rec = xz[sc]
        assert rec["n_valid_shots"] > 0
        assert len(rec["within_x_cov_matrix"]) == 4
        assert len(rec["within_z_cov_matrix"]) == 4
        assert len(rec["cross_xz_cov_matrix"]) == 4
        note = rec["interpretation_note"].lower()
        assert "does not prove physical x/z qubit crosstalk" in note

    # Correlated scenario has larger unnormalized within-basis check covariance than stationary baseline
    assert xz["correlated"]["within_x_cov_max_abs_offdiag"] > xz["stationary"]["within_x_cov_max_abs_offdiag"]
    assert xz["correlated"]["within_x_phi_max_offdiag"] > 0.05

    report_txt = (ctx["wp1_dir"] / "WP1_REPORT.md").read_text(encoding="utf-8").lower()
    assert "does not prove physical" in report_txt and "crosstalk" in report_txt
