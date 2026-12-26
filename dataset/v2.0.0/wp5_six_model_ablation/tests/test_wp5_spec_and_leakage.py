"""WP5 Unit Tests: Frozen 4+2 Specification Contract and Anti-Leakage Guarantees."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.provenance import load_yaml
from scripts.avid_dq.wp4_feature_mapping import expected_calibration_error, mcnemar_exact_or_chi2, wilson_ci


def test_wp5_frozen_specification_structure() -> None:
    cfg = load_yaml(REPO_ROOT / "configs" / "avid_dq" / "six_model_ablation_spec.yaml")
    sup = cfg["shortlist_4_plus_2"]["supervised_decoders"]
    rl = cfg["shortlist_4_plus_2"]["reinforcement_learning_controllers"]
    assert [m["id"] for m in sup] == ["mlp", "lstm", "st_transformer", "gnn"]
    assert [m["id"] for m in rl] == ["dqn", "r2d2"]
    assert cfg["track_a_google_d3"]["split_protocol"] == "2_fold_center_grouped_experiment_disjoint"
    assert cfg["track_b_avid_dq"]["split_protocol"] == "trajectory_disjoint_48_train_16_val_32_test"
    assert cfg["track_a_google_d3"]["rl_budget"]["simulator_calibration_source"] == "fold_train_centers_only"


def test_wp5_statistical_metric_primitives() -> None:
    ler, lo, hi = wilson_ci(300, 1000)
    assert abs(ler - 0.3) < 1e-9
    assert 0.27 < lo < ler < hi < 0.33
    ece = expected_calibration_error(np.array([0, 0, 1, 1]), np.array([0.1, 0.1, 0.9, 0.9]), n_bins=5)
    assert abs(ece - 0.1) < 1e-6
    mc = mcnemar_exact_or_chi2(np.array([1, 1, 1, 0]), np.array([0, 0, 1, 1]), np.array([1, 1, 1, 1]))
    assert mc["n01_a_better"] == 2 and mc["n10_b_better"] == 1
