"""V4.2 unit test: Structured NoiseBelief estimator modes & control independence."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.estimation.control_feature_extractor import extract_control_features_v4_2
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_belief
from avid.layer2.estimation.syndrome_feature_extractor import extract_syndrome_features_v4_2
from simulation.reference.code_model.code_registry import load_code_profile


def test_control_only_mode_is_independent_of_syndrome_magnitude():
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)

    cf_low = extract_control_features_v4_2({"n_ops": 20, "n_2q_ops": 10, "n_overlapping_ops": 0, "mean_delivered_cmd_ratio": 1.01, "zz_est_hz": 0.0})
    cf_hi = extract_control_features_v4_2({"n_ops": 20, "n_2q_ops": 10, "n_overlapping_ops": 8, "mean_delivered_cmd_ratio": 1.15, "zz_est_hz": 3.0e5})

    b_low, d_low = estimate_noise_belief(prof, reg, control_features=cf_low, mode="control_only")
    b_hi, d_hi = estimate_noise_belief(prof, reg, control_features=cf_hi, mode="control_only")
    assert d_low["streams_used"] == ["control"]
    assert d_low["predicted_regime"] == "R_S"
    assert d_hi["predicted_regime"] == "R_P"
    assert d_hi["p_pair_mean"] > d_low["p_pair_mean"]

    # Syndrome-only produces spatially differentiated single-qubit beliefs from hotspot check
    dx = np.zeros((32, 3, 4), dtype=np.uint8)
    dz = np.zeros((32, 3, 4), dtype=np.uint8)
    dx[:, :, 0] = 1
    sf = extract_syndrome_features_v4_2({"dX": dx, "dZ": dz})
    b_syn, d_syn = estimate_noise_belief(prof, reg, syndrome_features=sf, mode="syndrome_only", n_shots=32)
    assert d_syn["streams_used"] == ["syndrome"]
    assert np.std(b_syn.p_z_single) > 0.0
