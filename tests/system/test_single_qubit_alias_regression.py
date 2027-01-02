"""V4.2 system test (§19.5): Single-qubit alias regression — no forced pair attribution without pair evidence."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.estimation.control_feature_extractor import extract_control_features_v4_2
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_belief
from avid.layer2.estimation.syndrome_feature_extractor import extract_syndrome_features_v4_2
from simulation.reference.code_model.code_registry import load_code_profile


def test_single_qubit_alias_does_not_force_pair_attribution_under_clean_control():
    """When control telemetry shows ZERO overlap & small jitter, joint estimator stays R_S."""
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)
    rng = np.random.default_rng(1950)
    # Single-qubit hotspot with NO pair coupling
    dx = (rng.random((64, 3, 4)) < 0.03).astype(np.uint8)
    dx[:, :, 0] = (rng.random((64, 3)) < 0.12).astype(np.uint8)
    dz = (rng.random((64, 3, 4)) < 0.03).astype(np.uint8)
    sf = extract_syndrome_features_v4_2({"dX": dx, "dZ": dz})
    cf = extract_control_features_v4_2(
        {"n_ops": 32, "n_2q_ops": 16, "n_overlapping_ops": 0, "mean_delivered_cmd_ratio": 1.02, "zz_est_hz": 0.0}
    )
    belief, diag = estimate_noise_belief(prof, reg, syndrome_features=sf, control_features=cf, mode="joint", n_shots=64)
    assert diag["predicted_regime"] == "R_S"
    assert belief.confidence > 0.1
    assert np.std(belief.p_z_single) > 0.0
