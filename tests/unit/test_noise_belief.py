"""V4.2 unit test: NoiseBelief schema, validation, immutability & serialization."""

from __future__ import annotations

import numpy as np
import pytest

from avid.layer2.estimation.noise_belief import NOISE_BELIEF_SCHEMA_VERSION, NoiseBelief
from simulation.reference.code_model.code_registry import load_code_profile


def test_noise_belief_roundtrip_and_hash_integrity():
    p = load_code_profile(3)
    b = NoiseBelief(
        distance=3,
        profile_hash=p.profile_hash,
        p_x_single=np.linspace(0.005, 0.025, 9),
        p_z_single=np.full(9, 0.01),
        p_xx_pair={(0, 1): 0.015},
        p_zz_pair={(1, 2): 0.02},
        p_xz_pair={},
        p_burst=0.1,
        temporal_rho=0.5,
        uncertainty={"std_single": 0.01, "std_pair": 0.02},
        round_index=2,
        confidence=0.8,
        validity={"syndrome": True, "control": True},
    )
    assert b.schema_version == NOISE_BELIEF_SCHEMA_VERSION
    d = b.to_dict()
    b2 = NoiseBelief.from_dict(d)
    assert b2.content_hash() == b.content_hash()
    assert np.allclose(b2.p_x_single, b.p_x_single)

    # Tampered hash must raise.
    d["p_burst"] = 0.9
    with pytest.raises(ValueError, match="content_hash mismatch"):
        NoiseBelief.from_dict(d)


def test_noise_belief_rejects_invalid_inputs():
    p = load_code_profile(3)
    with pytest.raises(ValueError, match="shape"):
        NoiseBelief(
            distance=3, profile_hash=p.profile_hash,
            p_x_single=np.full(5, 0.01), p_z_single=np.full(9, 0.01),
            p_xx_pair={}, p_zz_pair={}, p_xz_pair={},
            p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.5, validity={},
        )
    with pytest.raises(ValueError, match="finite"):
        NoiseBelief(
            distance=3, profile_hash=p.profile_hash,
            p_x_single=np.array([np.nan] + [0.01] * 8), p_z_single=np.full(9, 0.01),
            p_xx_pair={}, p_zz_pair={}, p_xz_pair={},
            p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.5, validity={},
        )
    with pytest.raises(ValueError, match="Self-edge"):
        NoiseBelief(
            distance=3, profile_hash=p.profile_hash,
            p_x_single=np.full(9, 0.01), p_z_single=np.full(9, 0.01),
            p_xx_pair={(2, 2): 0.01}, p_zz_pair={}, p_xz_pair={},
            p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.5, validity={},
        )
    # Profile hash mismatch rejected.
    b = NoiseBelief(
        distance=3, profile_hash=p.profile_hash,
        p_x_single=np.full(9, 0.01), p_z_single=np.full(9, 0.01),
        p_xx_pair={}, p_zz_pair={}, p_xz_pair={},
        p_burst=0.0, temporal_rho=0.0, uncertainty={}, round_index=0, confidence=0.5, validity={},
    )
    with pytest.raises(ValueError, match="profile_hash mismatch"):
        b.validate_against_profile(distance=3, profile_hash="00000000deadbeef")
