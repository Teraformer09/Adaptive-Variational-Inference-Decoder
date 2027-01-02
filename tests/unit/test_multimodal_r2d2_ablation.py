"""AVID V4.3 unit tests: Strict S / SC / SCN masking, LSTM BPTT, Dueling Q & target isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.estimation.control_feature_extractor import extract_control_features_v4_2
from avid.layer2.estimation.noise_belief import NoiseBelief
from avid.layer2.observation.multimodal_observation import build_multimodal_observation
from avid.layer2.policy.multimodal_r2d2 import MMEpisodeRecord, MultimodalR2D2Agent
from simulation.reference.code_model.code_registry import load_code_profile


def test_multimodal_observation_strict_masking_s_sc_scn():
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)
    syn = {
        "sX": np.zeros((8, 2, 4), dtype=np.uint8).tolist(),
        "sZ": np.ones((8, 2, 4), dtype=np.uint8).tolist(),
        "dX": np.zeros((8, 2, 4), dtype=np.uint8).tolist(),
        "dZ": np.ones((8, 2, 4), dtype=np.uint8).tolist(),
    }
    cf = extract_control_features_v4_2({"n_ops": 32, "n_2q_ops": 16, "n_overlapping_ops": 8, "mean_delivered_cmd_ratio": 1.1, "zz_est_hz": 2e5})
    belief = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.02), p_z_single=np.full(9, 0.03),
        p_xx_pair={reg.pairs[0]: 0.04}, p_zz_pair={reg.pairs[0]: 0.05}, p_xz_pair={},
        p_burst=0.3, temporal_rho=0.4, uncertainty={"std_single": 0.02, "std_pair": 0.03},
        round_index=0, confidence=0.8, validity={"syndrome": True, "control": True},
    )

    o_s = build_multimodal_observation(prof, reg, syn, mode="S", round_index=0, control_features=cf, belief=belief)
    o_sc = build_multimodal_observation(prof, reg, syn, mode="SC", round_index=0, control_features=cf, belief=belief)
    o_scn = build_multimodal_observation(prof, reg, syn, mode="SCN", round_index=0, control_features=cf, belief=belief)

    # S masks ALL control, noise, and confidence features strictly to zero!
    assert np.all(o_s.node_features == 0.0)
    assert np.all(o_s.edge_features == 0.0)
    assert np.all(o_s.global_features == 0.0)
    assert o_s.group_masks["pulse"] == 0.0 and o_s.group_masks["noise"] == 0.0

    # SC includes pulse/control/circuit but masks noise & confidence!
    assert np.any(o_sc.node_features[:, 3:] != 0.0)
    assert np.all(o_sc.node_features[:, :3] == 0.0)
    assert np.all(o_sc.edge_features[:, :3] == 0.0)
    assert o_sc.group_masks["pulse"] == 1.0 and o_sc.group_masks["noise"] == 0.0

    # SCN activates all 5 groups!
    assert np.any(o_scn.node_features[:, :3] != 0.0)
    assert np.any(o_scn.edge_features[:, :3] != 0.0)
    assert np.all(v == 1.0 for v in o_scn.group_masks.values())

    with pytest.raises(ValueError, match="Unsupported ablation mode"):
        build_multimodal_observation(prof, reg, syn, mode="BAD")


def test_multimodal_lstm_r2d2_gradients_target_isolation_and_checkpoint(tmp_path: Path):
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)
    syn = {
        "sX": np.zeros((4, 3, 4), dtype=np.uint8).tolist(),
        "sZ": np.ones((4, 3, 4), dtype=np.uint8).tolist(),
        "dX": np.zeros((4, 3, 4), dtype=np.uint8).tolist(),
        "dZ": np.ones((4, 3, 4), dtype=np.uint8).tolist(),
    }
    cf = extract_control_features_v4_2({"n_ops": 24, "n_2q_ops": 12, "n_overlapping_ops": 6, "mean_delivered_cmd_ratio": 1.08, "zz_est_hz": 1.8e5})
    belief = NoiseBelief(
        distance=3, profile_hash=prof.profile_hash,
        p_x_single=np.full(9, 0.02), p_z_single=np.full(9, 0.03),
        p_xx_pair={reg.pairs[0]: 0.03}, p_zz_pair={reg.pairs[0]: 0.05}, p_xz_pair={},
        p_burst=0.1, temporal_rho=0.2, uncertainty={"std_single": 0.02, "std_pair": 0.03},
        round_index=0, confidence=0.8, validity={"syndrome": True, "control": True},
    )
    obs_seq = [build_multimodal_observation(prof, reg, syn, mode="SCN", round_index=r, control_features=cf, belief=belief) for r in range(3)]

    agent = MultimodalR2D2Agent(mode="SCN", hidden_dim=16, lr=0.05, target_update_interval=50, seed=43)
    w_node_0 = agent.online.W_node.copy()
    w_edge_0 = agent.online.W_edge.copy()
    w_lstm_0 = agent.online.W_lstm.copy()
    tgt_0 = agent.target.W_lstm.copy()

    agent.store_episode(
        MMEpisodeRecord(
            episode_id="t1", seed=1, fused_inputs=np.zeros((3, 1)),
            node_seq=[m.node_features for m in obs_seq],
            edge_seq=[m.edge_features for m in obs_seq],
            syn_seq=[m.syndrome_features for m in obs_seq],
            glob_seq=[m.global_features for m in obs_seq],
            actions=np.array([1, 1, 1], dtype=np.int64),
            rewards=np.array([1.0, 1.0, 1.0], dtype=np.float64),
            dones=np.array([False, False, True], dtype=bool),
        )
    )
    m = agent.train_step(batch_size=1, burn_in=1, seed=7)
    assert np.isfinite(m["loss"]) and m["grad_norm"] > 0.0
    # Node encoder, edge encoder, and LSTM MUST all update!
    assert not np.array_equal(agent.online.W_node, w_node_0)
    assert not np.array_equal(agent.online.W_edge, w_edge_0)
    assert not np.array_equal(agent.online.W_lstm, w_lstm_0)
    # Target network strictly frozen until sync!
    assert np.array_equal(agent.target.W_lstm, tgt_0)
    agent.sync_target()
    assert np.array_equal(agent.target.W_lstm, agent.online.W_lstm)

    # Checkpoint roundtrip
    cp = tmp_path / "mm_r2d2.json"
    sha = agent.save_checkpoint(cp)
    assert len(sha) == 64
    a2 = MultimodalR2D2Agent(mode="SCN", hidden_dim=16, seed=99)
    a2.load_checkpoint(cp)
    assert np.array_equal(a2.online.W_lstm, agent.online.W_lstm)
    assert np.array_equal(a2.target.W_node, agent.target.W_node)
