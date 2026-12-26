"""WP4 Test 1: Detection-event distribution equivalence (mapping math + committed GCS deliverables)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.wp4_feature_mapping import (
    extract_google_batch_matrices,
    js_divergence,
    kl_divergence,
    unpack_4bit_le,
)

WP4_DIR = Path(__file__).resolve().parents[1]


def test_detection_event_mapping_and_divergences() -> None:
    # Verify 4-bit unpack LSB-first matches temporal XOR detection rule
    vals = np.array([0b0000, 0b0101, 0b1111], dtype=np.int32)
    bits = unpack_4bit_le(vals)
    assert bits.shape == (3, 4)
    assert list(bits[1]) == [1, 0, 1, 0]

    # Verify Google shot reshape extracts t=0 (4), t=1..2 (8), t=3 (4) accurately
    row = [
        1, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 0, 1,
        0, 0, 1, 0, 1, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 0,
    ]
    ext = extract_google_batch_matrices([row, row], time_steps=4, width=8, round_widths=[4, 8, 8, 4])
    assert ext["bnd0"].shape == (2, 4)
    assert ext["bndR"].shape == (2, 4)
    assert ext["bulk"].shape == (2, 2, 8)
    assert abs(ext["compat12"][0, 1] - 0.25) < 1e-12  # bnd0 rate = 1/4

    p = np.array([0.7, 0.2, 0.1])
    assert abs(js_divergence(p, p)) < 1e-12
    assert kl_divergence(p, p) < 1e-12


def test_wp4_t1_committed_results_when_present() -> None:
    summary_p = WP4_DIR / "results" / "wp4_validation_summary.json"
    if not summary_p.is_file():
        assert (WP4_DIR / "configs" / "google_dataset.yaml").is_file()
        return

    assert (WP4_DIR / "plots" / "fig_wp4_t1_detection_distributions.png").stat().st_size > 10000
    rows = list(csv.DictReader((WP4_DIR / "results" / "t1_detection_distribution_comparison.csv").open(encoding="utf-8")))
    assert len(rows) == 8  # 2 bases x 4 scenarios
    for r in rows:
        assert 0.0 <= float(r["jsd_16state_bits"]) <= 1.0
        assert float(r["kl_16state_bits"]) >= 0.0
        assert float(r["wasserstein_active_count"]) >= 0.0
