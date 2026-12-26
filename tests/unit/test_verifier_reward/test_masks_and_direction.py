"""Tests for directed adjacency convention, row-normalization, and zero leakage from masked nodes."""
from __future__ import annotations

import numpy as np

from training.rewards.verifier_reward import (
    FiveStageVerifierRewardProcessor,
    build_initial_verifier_graph,
    build_operational_verifier_obs,
    normalize_directed_adjacency,
)


def test_directed_adjacency_convention_target_from_source() -> None:
    A = build_initial_verifier_graph(batch_size=1)
    # In dependency (r=0), edge (source=1 stability -> target=0 performance) must set A[0, 0, target=0, source=1] == 1
    assert A[0, 0, 0, 1] == 1.0
    # Edge (source=0 -> target=3) sets A[0, 0, 3, 0] == 1.0
    assert A[0, 0, 3, 0] == 1.0
    # Dependency is directed: (source=1 -> target=2) is present, (source=2 -> target=1) is NOT
    assert A[0, 0, 2, 1] == 1.0
    assert A[0, 0, 1, 2] == 0.0

    # Row normalization sums to 1 for every valid node
    mask = np.array([[True, True, True, False, True]])
    An = normalize_directed_adjacency(A, node_mask=mask)
    for target in (0, 1, 2, 4):
        assert np.isclose(An[0, 0, target].sum(), 1.0)
        assert An[0, 0, target, 3] == 0.0  # masked source never contributes
    assert np.allclose(An[0, :, 3, :], 0.0)


def test_masked_node_perturbation_zero_leakage() -> None:
    proc = FiveStageVerifierRewardProcessor(hidden_dim=16, num_graph_blocks=2, seed=7)
    o1 = build_operational_verifier_obs(
        risk_before=0.12,
        risk_after=0.08,
        risk_confidence=0.85,
        switch_rate=0.1,
        missed_adaptation=0.0,
        commit_valid=1.0,
        cal_time_us=120.0,
        infer_time_us=40.0,
        commit_time_us=20.0,
        generalisation_gap=None,  # Node 3 masked
        regime_scores=None,       # Node 4 masked
    )
    proc.fit_normalizer([o1])

    feats_perturbed = o1.features.copy()
    feats_perturbed[0, 3, :] = 1e6   # wild junk on masked node 3
    feats_perturbed[0, 4, :] = -1e6  # wild junk on masked node 4
    o2 = type(o1)(
        features=feats_perturbed,
        node_mask=o1.node_mask,
        feat_mask=o1.feat_mask,
        verifier_type=o1.verifier_type,
        regime_vec=o1.regime_vec,
    )
    z1, _, d1 = proc.encode_state(o1)
    z2, _, d2 = proc.encode_state(o2)
    assert np.max(np.abs(z1 - z2)) < 1e-12
    assert abs(d1 - d2) < 1e-12
