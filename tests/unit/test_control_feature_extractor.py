"""V4.2 unit test: Independent control feature extraction."""

from __future__ import annotations

import pytest

from avid.layer2.estimation.control_feature_extractor import extract_control_features_v4_2, extract_control_sequence


def test_control_feature_extractor_preserves_missing_coupling_masks():
    missing = extract_control_features_v4_2(None, round_index=1)
    assert missing.validity["telemetry_present"] is False
    assert missing.validity["coupling_zz_present"] is False

    rec = {
        "n_ops": 40,
        "n_2q_ops": 20,
        "n_overlapping_ops": 10,
        "mean_duration_s": 5.2e-7,
        "mean_delivered_cmd_ratio": 1.12,
        "zz_est_hz": 1.8e5,
    }
    cf = extract_control_features_v4_2(rec, round_index=2)
    assert cf.validity["telemetry_present"] is True
    assert cf.validity["coupling_zz_present"] is True
    assert cf.validity["coupling_xx_present"] is False  # never invented!
    assert abs(cf.overlap_fraction - 0.25) < 1e-9
    assert abs(cf.cmd_delivery_deviation - 0.12) < 1e-9
    assert cf.zz_est_hz == 1.8e5
    assert cf.xx_est_hz == 0.0

    seq = extract_control_sequence({0: rec, 1: rec, 2: {**rec, "mean_delivered_cmd_ratio": 1.0}}, 3)
    assert len(seq) == 3

    with pytest.raises(ValueError):
        extract_control_features_v4_2({"n_ops": -1})
