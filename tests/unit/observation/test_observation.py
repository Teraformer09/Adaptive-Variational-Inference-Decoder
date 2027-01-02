"""T46 — Unit tests for control_feature_extractor, syndrome_feature_extractor & observation_aligner."""

from pathlib import Path
import numpy as np
import yaml

from avid.layer2.observation.control_feature_extractor import extract_control_features
from avid.layer2.observation.observation_aligner import align_episode_observations
from avid.layer2.observation.syndrome_feature_extractor import extract_syndrome_features

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_observation_extractors_and_fallback_mask() -> None:
    contract = yaml.safe_load((REPO_ROOT / "architecture/contracts/control_observation_v1.yaml").read_text())
    assert contract["contract_id"] == "control_observation_v1"

    cf_miss, m_miss = extract_control_features(None)
    assert m_miss == 0.0 and np.all(cf_miss == 0.0)

    syn = {
        "rounds": 2,
        "sX": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "sZ": np.ones((4, 2, 4), dtype=np.uint8).tolist(),
        "dX": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "dZ": np.ones((4, 2, 4), dtype=np.uint8).tolist(),
    }
    sf = extract_syndrome_features(syn, round_index=0)
    assert sf.shape == (6,) and sf[0] == 0.0 and sf[1] == 1.0
    aligned = align_episode_observations(syn, {0: {"n_ops": 10, "n_2q_ops": 6, "n_overlapping_ops": 2, "mean_duration_s": 3e-7, "mean_delivered_cmd_ratio": 1.0}})
    assert aligned[0].used_mode == "joint_control_syndrome"
    assert aligned[1].used_mode == "syndrome_only_fallback"
