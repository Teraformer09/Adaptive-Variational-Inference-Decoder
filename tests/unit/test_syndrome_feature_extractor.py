"""V4.2 unit test: Spatial-temporal syndrome feature extraction & missing rounds."""

from __future__ import annotations

import numpy as np
import pytest

from avid.layer2.estimation.syndrome_feature_extractor import extract_syndrome_features_v4_2


def test_syndrome_feature_extractor_spatial_hotspot_and_missing():
    miss = extract_syndrome_features_v4_2(None)
    assert miss.validity["syndrome_present"] is False

    dx = np.zeros((20, 3, 4), dtype=np.uint8)
    dz = np.zeros((20, 3, 4), dtype=np.uint8)
    dx[:, :, 0] = 1  # strong hotspot on X-check 0
    dx[:, 2, 1] = 1  # temporal burst in round 2
    sf = extract_syndrome_features_v4_2({"dX": dx, "dZ": dz})
    assert sf.validity["syndrome_present"] is True
    assert sf.x_check_rates[0] > sf.x_check_rates[2]
    assert sf.spatial_concentration_x > 1.5
    assert sf.burst_score > 0.0

    with pytest.raises(ValueError, match="3-D"):
        extract_syndrome_features_v4_2({"dX": np.zeros((4, 4)), "dZ": np.zeros((4, 4))})
