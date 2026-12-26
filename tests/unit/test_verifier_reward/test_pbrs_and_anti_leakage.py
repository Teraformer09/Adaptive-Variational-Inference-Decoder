"""Tests for PBRS telescoping invariance, terminal potential zeroing, and anti-leakage rejection."""
from __future__ import annotations

import numpy as np
import pytest

from training.rewards.verifier_reward import (
    FiveStageVerifierRewardProcessor,
    build_operational_verifier_obs,
)


def _make_obs(step: int) -> object:
    return build_operational_verifier_obs(
        risk_before=0.15 - 0.01 * step,
        risk_after=0.14 - 0.01 * step,
        risk_confidence=0.80,
        switch_rate=0.05 * (step % 2),
        missed_adaptation=0.0,
        commit_valid=1.0,
        cal_time_us=50.0,
        infer_time_us=25.0,
        commit_time_us=10.0,
        generalisation_gap=0.01,
        regime_scores={"stationary": 0.9, "correlated": 0.8, "burst": 0.7, "drift": 0.75},
    )


def test_pbrs_telescoping_sum_exact() -> None:
    gamma = 0.96
    proc = FiveStageVerifierRewardProcessor(hidden_dim=16, gamma=gamma, phi_max=0.5, lambda_s=0.0, lambda_p=1.0, seed=13)
    ep = [_make_obs(t) for t in range(9)]
    proc.fit_and_freeze_potential([ep[:-1]], [[0.1 * t for t in range(8)]])

    mem = proc.stage4.init_state(1)
    z0, _, _ = proc.encode_state(ep[0], mem_prev=mem)
    phi_0 = float(proc.stage5.potential(z0, done=False)[0])

    discounted_sum = 0.0
    for t in range(8):
        out, mem = proc.step_reward(
            r_dense=0.0,
            obs_curr=ep[t],
            obs_next=ep[t + 1],
            mem_curr=mem,
            done=(t == 7),
        )
        discounted_sum += (gamma ** t) * out["f_potential"]
        if t == 7:
            assert out["phi_next"] == 0.0
    assert abs(discounted_sum + phi_0) < 1e-12


def test_ground_truth_keys_rejected_and_frozen_head() -> None:
    with pytest.raises(ValueError, match="forbidden ground-truth"):
        build_operational_verifier_obs(
            risk_before=0.1,
            risk_after=0.09,
            risk_confidence=0.9,
            switch_rate=0.0,
            missed_adaptation=0.0,
            commit_valid=1.0,
            cal_time_us=10.0,
            infer_time_us=10.0,
            commit_time_us=10.0,
            extra_telemetry={"heldout_ground_truth_ler": 0.03},
        )

    proc = FiveStageVerifierRewardProcessor(hidden_dim=16, seed=9)
    ep = [_make_obs(t) for t in range(3)]
    proc.fit_and_freeze_potential([ep], [[0.0, 0.1, 0.2]])
    with pytest.raises(RuntimeError, match="freeze"):
        proc.stage5.fit_potential_ridge(np.zeros((3, 16)), np.zeros(3))


def test_sparse_event_rules_gate_on_commit_and_alias() -> None:
    proc = FiveStageVerifierRewardProcessor(hidden_dim=16, seed=5)
    head = proc.stage5
    assert head.sparse_event_reward(risk_delta=0.03, commit_valid=1.0, starved=False, disagreement_scalar=1.0) == 1.0
    assert head.sparse_event_reward(risk_delta=0.03, commit_valid=0.0, starved=False, disagreement_scalar=1.0) == -1.0
    assert head.sparse_event_reward(risk_delta=0.03, commit_valid=1.0, starved=True, disagreement_scalar=1.0) == -1.0
    assert head.sparse_event_reward(risk_delta=0.03, commit_valid=1.0, starved=False, disagreement_scalar=1.0, unvetoed_alias_flag=True) == -1.0
    assert head.sparse_event_reward(risk_delta=0.0, commit_valid=1.0, starved=False, disagreement_scalar=1.0, burst_recovered=True) == 0.5
