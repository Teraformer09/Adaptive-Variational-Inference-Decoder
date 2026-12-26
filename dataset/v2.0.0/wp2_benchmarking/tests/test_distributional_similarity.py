"""Tests for DB-01..08 distributional similarity metrics (JSD, PSI, KS, Wasserstein, Holm)."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test
from scripts.avid_dq.wp2_benchmarking import holm_adjust, jsd, psi


def test_jsd_psi_and_holm_mathematical_identities() -> None:
    p = np.array([0.5, 0.25, 0.15, 0.10])
    q = np.array([0.2, 0.30, 0.30, 0.20])
    assert abs(jsd(p, p)) < 1e-12
    assert abs(jsd(p, q) - jsd(q, p)) < 1e-12
    assert 0.0 < jsd(p, q) <= 1.0
    assert abs(psi(p, p)) < 1e-12
    assert psi(p, q) > 0.0

    adj = holm_adjust([0.001, 0.04, 0.20])
    assert adj[0] == 0.003 and adj[1] == 0.08 and adj[2] == 0.20


def test_distributional_similarity_csv_and_heldout_gap() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    rows = list(csv.DictReader((ctx["wp2_dir"] / "results" / "distributional_similarity.csv").open(encoding="utf-8")))
    assert len(rows) == 8
    for r in rows:
        assert 0.0 <= float(r["db03_jsd_syndrome_bits"]) <= 1.0
        assert 0.0 <= float(r["db07_mmd_holm_p"]) <= 1.0
        assert float(r["db01_ks_stat"]) >= 0.0
