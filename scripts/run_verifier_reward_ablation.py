#!/usr/bin/env python3
"""End-to-End 5-Stage Verifier-Driven Sparse Reward Ablation (WP5 Track B2, Pure NumPy).

Evaluates five strictly controlled reward-pathway arms using the canonical pure-NumPy
R2D2Network (82-D LSTM, 6 actions, gamma=0.96) trained PURELY via TD loss (zero oracle
action-margin or gain-supervision leakage: action_margin_weight=0.0, gain_loss_weight=0.0):

  - arm0_dense_only          : R_dense only (lambda_s=0.0,  lambda_p=0.0)
  - arm1_dense_plus_event    : R_dense + 0.25 * R_event (no GNN)
  - arm2_dense_plus_pbrs_2blk: R_dense + 0.40 * F_potential (frozen 2-block 5-stage PBRS)
  - arm3_full_5stage_2blk    : R_dense + 0.25 * R_event + 0.40 * F_potential (2-block)
  - arm4_full_5stage_1blk    : R_dense + 0.25 * R_event + 0.40 * F_potential (1-block depth check)

Plus reference baselines on the IDENTICAL 32 held-out AVID-DQ test trajectories (131,072 rounds):
  - static_prior_k3
  - avid_eb_heuristic
  - r2d2_v2_frozen_82d (`checkpoints/v2/r2d2_v2_trained.bin`)
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from training.algorithms.loss import compute_n_step_transformed_td_loss
from training.algorithms.target_network import TargetNetworkManager
from training.environments.decoder_in_loop import (
    STATIC_LUT_Z,
    count_logical_z_failures,
    decode_window_minsum_osd0_z,
    project_q78_weights_d3,
)
from training.environments.noise_regime_sampler import sample_physical_noise_trajectory
from training.environments.qec_episode_generator import _StandaloneSyndromeLaplaceAdapter
from training.export.export_checkpoint import load_r2d2_checkpoint_bin
from training.models.r2d2_network import ACTION_DEFINITIONS, R2D2Network
from training.observations.observation_builder import ObservationBuilder
from training.replay.prioritized_replay import PrioritizedSequenceReplayBuffer
from training.replay.sequence_sampler import slice_episode_into_segments
from training.rewards.noise_aware_reward import (
    CANONICAL_REGIMES,
    compute_noise_aware_reward,
    resolve_regime_responsibilities,
)
from training.rewards.verifier_reward import (
    FiveStageVerifierRewardProcessor,
    VerifierObservation,
    build_operational_verifier_obs,
)

SCENARIOS = ("stationary", "correlated", "burst", "drifting")
FAM_MAP = {
    "stationary": "gaussian_stationary",
    "correlated": "crosstalk_heavy",
    "burst": "burst_interference",
    "drifting": "drift_nonstationary",
}
GAMMA = 0.96
SEEDS = (2026, 2027, 2028)
OUT_DIR = REPO_ROOT / "dataset" / "wp5_six_model_ablation" / "verifier_reward_ablation"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_wilcoxon(a: List[float], b: List[float]) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def load_avid_dq_splits() -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    p = REPO_ROOT / "dataset" / "main" / "avid_dq_inputs_shots.csv"
    tr, te = [], []
    seen_tr, seen_te = set(), set()
    with p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tid, pt, sc, sd = row["trajectory_id"], row["partition"], row["noise_scenario"], int(row["seed"])
            if pt == "train" and tid not in seen_tr:
                seen_tr.add(tid)
                tr.append((sc, sd))
            elif pt == "test" and tid not in seen_te:
                seen_te.add(tid)
                te.append((sc, sd))
    return tr, te


def operational_risk_proxy(post: Dict[str, Any], action_id: int) -> Tuple[float, float]:
    """Purely operational logical-risk proxy + confidence from posterior/syndrome stats (ZERO truth LER)."""
    pm = np.asarray(post["posterior_mean_21"], dtype=np.float64)
    pv = np.asarray(post["posterior_var_21"], dtype=np.float64)
    hx = np.asarray(post["hist_x_16"], dtype=np.float64)
    non_triv = 1.0 - float(hx[0])
    pair_mass = float(np.max(pm[9:21]))
    # Lower estimated risk when pair_weight_scale matches observed crosstalk mass
    pair_s = float(ACTION_DEFINITIONS[action_id]["pair_weight_scale"])
    expected_match = float(np.clip(pair_mass / 0.04, 0.0, 1.3))
    mismatch_proxy = abs(pair_s - expected_match)
    risk = float(np.clip(0.35 * non_triv + 0.08 * mismatch_proxy, 0.0, 1.0))
    conf = float(np.clip(1.0 / (1.0 + 200.0 * float(np.mean(pv))), 0.05, 0.99))
    return risk, conf


def collect_episode_rollout(
    sc: str,
    tr_seed: int,
    policy_mode: str,
    rng: np.random.Generator,
    epsilon: float = 0.0,
) -> Dict[str, Any]:
    """Roll out 16 epochs x 256 rounds in closed-loop Q7.8 BP + OSD-0, recording operational verifier obs."""
    phys = sample_physical_noise_trajectory(family=FAM_MAP[sc], num_epochs=16, seed=tr_seed)
    adapter = _StandaloneSyndromeLaplaceAdapter(temporal_beta=0.55)
    obs_builder = ObservationBuilder(max_config_age_epochs=16)
    ep_rng = np.random.default_rng(tr_seed + 777)

    from training.environments.decoder_in_loop import sample_d3_circuit_window

    cur_win = sample_d3_circuit_window(
        ep_rng,
        phys["theta_z_seq"][0],
        phys["theta_x_seq"][0],
        window_rounds=256,
        readout_flip_prob=float(phys["readout_flip_seq"][0]),
        streak3_prob=float(phys["streak3_prob_seq"][0]),
    )
    post_cur = adapter.step_from_syndrome_windows(cur_win["sx"], cur_win["sz"], recalibrate=False)
    obs_vec = obs_builder.build_from_posterior_and_syndromes(
        post_cur, syndromes_x=cur_win["sx"], syndromes_z=cur_win["sz"]
    )["observation_82"].astype(np.float64)

    resp = resolve_regime_responsibilities(regime=str(phys["canonical_regime"]))
    regime_vec = np.array([resp[r] for r in CANONICAL_REGIMES], dtype=np.float64)

    obs_l, act_l, rew_dense_l, done_l = [], [], [], []
    ver_obs_l: List[VerifierObservation] = []
    risk_proxy_l: List[float] = []
    burst_rec_l: List[bool] = []
    alias_risk_l: List[bool] = []

    prev_a = 0
    r_prev, c_prev = operational_risk_proxy(post_cur, prev_a)
    ver_obs_l.append(
        build_operational_verifier_obs(
            risk_before=r_prev,
            risk_after=r_prev,
            risk_confidence=c_prev,
            switch_rate=0.0,
            missed_adaptation=0.0,
            commit_valid=1.0,
            cal_time_us=0.0,
            infer_time_us=30.0,
            commit_time_us=0.0,
            regime_vec=regime_vec,
        )
    )
    risk_proxy_l.append(r_prev)

    tot_fail = 0
    tot_rounds = 0
    for ep_k in range(16):
        if policy_mode == "explore_mixed":
            # Balanced behavioral exploration covering all 6 actions + burst/crosstalk heuristics
            if rng.random() < epsilon:
                act = int(rng.integers(0, 6))
            else:
                max_pair = float(np.max(obs_vec[9:21]))
                act = 4 if float(obs_vec[79]) > 0.15 else (2 if max_pair > 0.035 else (1 if max_pair > 0.018 else 0))
        else:
            act = 0

        spec = ACTION_DEFINITIONS[act]
        adapter.configure_from_action(float(spec["temporal_beta"]), recalibrate=bool(spec["recalibrate"]))
        post_act = adapter.step_from_syndrome_windows(
            cur_win["sx"], cur_win["sz"], recalibrate=bool(spec["recalibrate"])
        )
        pm = np.asarray(post_act["posterior_mean_21"], dtype=np.float64)
        w_q78 = project_q78_weights_d3(
            qubit_p=pm[:9],
            alphas=pm[9:],
            pair_weight_scale=float(spec["pair_weight_scale"]),
            qubit_gains=None,
            fallback=bool(spec["fallback"]),
        )
        corr_act = decode_window_minsum_osd0_z(cur_win["sx"], w_q78=w_q78, bp_iterations=int(spec["bp_iterations"]))
        n_act = count_logical_z_failures(cur_win["err_z"], corr_act)
        n_stat = count_logical_z_failures(cur_win["err_z"], STATIC_LUT_Z[cur_win["sx"]])
        tot_fail += n_act
        tot_rounds += 256

        r_dense = float(
            compute_noise_aware_reward(
                action_id=act,
                qubit_gains=np.zeros(9, dtype=np.float64),
                ler_action=float(n_act / 256.0),
                ler_reference=float(n_stat / 256.0),
                regime=str(phys["canonical_regime"]),
                prev_action_id=prev_a,
                in_burst=bool(phys["in_burst_seq"][ep_k]),
                post_burst_recovery=bool(phys["post_burst_seq"][ep_k]),
                is_corrupted=bool(phys["is_corrupted_seq"][ep_k]),
            )["reward/total_reward"]
        )

        obs_l.append(obs_vec.copy())
        act_l.append(act)
        rew_dense_l.append(r_dense)
        done = ep_k == 15
        done_l.append(1.0 if done else 0.0)

        obs_builder.record_action_update(config_changed=(act != prev_a))
        switched = 1.0 if act != prev_a else 0.0
        missed = 1.0 if (bool(phys["in_burst_seq"][ep_k]) and act == 0) else 0.0
        cal_us = 250.0 if spec["recalibrate"] else 0.0
        inf_us = 22.0 * int(spec["bp_iterations"])
        com_us = 45.0 if switched > 0.0 else 0.0

        r_after, c_after = operational_risk_proxy(post_act, act)
        # Operational alias-risk flag: aggressive pair projection when syndrome parity is sparse & high-var
        unvetoed_alias = bool(float(spec["pair_weight_scale"]) >= 1.15 and float(np.max(pm[9:21])) < 0.022 and not spec["fallback"])
        burst_rec = bool(phys["post_burst_seq"][ep_k] and spec["recalibrate"])
        burst_rec_l.append(burst_rec)
        alias_risk_l.append(unvetoed_alias)

        if not done:
            cur_win = sample_d3_circuit_window(
                ep_rng,
                phys["theta_z_seq"][ep_k + 1],
                phys["theta_x_seq"][ep_k + 1],
                window_rounds=256,
                readout_flip_prob=float(phys["readout_flip_seq"][ep_k + 1]),
                streak3_prob=float(phys["streak3_prob_seq"][ep_k + 1]),
            )
            post_nxt = adapter.step_from_syndrome_windows(cur_win["sx"], cur_win["sz"], recalibrate=False)
            obs_vec = obs_builder.build_from_posterior_and_syndromes(
                post_nxt, syndromes_x=cur_win["sx"], syndromes_z=cur_win["sz"]
            )["observation_82"].astype(np.float64)
            r_next, c_next = operational_risk_proxy(post_nxt, act)
        else:
            r_next, c_next = r_after, c_after

        ver_obs_l.append(
            build_operational_verifier_obs(
                risk_before=r_prev,
                risk_after=r_next,
                risk_confidence=c_next,
                switch_rate=switched,
                missed_adaptation=missed,
                commit_valid=1.0,
                cal_time_us=cal_us,
                infer_time_us=inf_us,
                commit_time_us=com_us,
                regime_vec=regime_vec,
            )
        )
        risk_proxy_l.append(r_next)
        r_prev = r_next
        prev_a = act

    return {
        "scenario": sc,
        "seed": tr_seed,
        "regime": str(phys["canonical_regime"]),
        "obs": np.stack(obs_l),
        "actions": np.asarray(act_l, dtype=np.int64),
        "rewards_dense": np.asarray(rew_dense_l, dtype=np.float64),
        "dones": np.asarray(done_l, dtype=np.float64),
        "ver_obs": ver_obs_l,  # length 17 (s_0 .. s_16)
        "risk_proxy": risk_proxy_l,  # length 17
        "burst_recovered": burst_rec_l,
        "unvetoed_alias": alias_risk_l,
        "ler": float(tot_fail / max(1, tot_rounds)),
    }


def shape_episodes_for_arm(
    episodes: List[Dict[str, Any]],
    processor: Optional[FiveStageVerifierRewardProcessor],
    lambda_s: float,
    lambda_p: float,
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    shaped: List[np.ndarray] = []
    ev_vals, pot_vals = [], []
    for ep in episodes:
        r_d = ep["rewards_dense"]
        if processor is None or (lambda_s == 0.0 and lambda_p == 0.0):
            shaped.append(r_d.copy())
            continue
        processor.stage5.lambda_s = lambda_s
        processor.stage5.lambda_p = lambda_p
        mem = processor.stage4.init_state(1)
        out_r = np.zeros_like(r_d)
        for t in range(len(r_d)):
            res, mem = processor.step_reward(
                r_dense=float(r_d[t]),
                obs_curr=ep["ver_obs"][t],
                obs_next=ep["ver_obs"][t + 1],
                mem_curr=mem,
                done=(ep["dones"][t] > 0.5),
                starved=False,
                burst_recovered=ep["burst_recovered"][t],
                unvetoed_alias_flag=ep["unvetoed_alias"][t],
            )
            out_r[t] = res["r_total"]
            ev_vals.append(res["r_event"])
            pot_vals.append(res["f_potential"])
        shaped.append(out_r)
    stats = {
        "mean_r_event": round(float(np.mean(ev_vals)) if ev_vals else 0.0, 4),
        "mean_f_pot": round(float(np.mean(pot_vals)) if pot_vals else 0.0, 5),
        "std_f_pot": round(float(np.std(pot_vals)) if pot_vals else 0.0, 5),
    }
    return shaped, stats


def train_pure_rl_r2d2(
    episodes: List[Dict[str, Any]],
    shaped_rewards: List[np.ndarray],
    seed: int,
    num_updates: int = 160,
    batch_size: int = 16,
    lr: float = 0.0020,
) -> R2D2Network:
    """Train R2D2Network purely via TD loss (zero oracle action-margin/gain supervision)."""
    net = R2D2Network(input_dim=82, hidden_dim=64, num_actions=6, num_qubits=9, seed=seed)
    target_mgr = TargetNetworkManager(online_net=net, sync_interval=25, tau=1.0)
    replay = PrioritizedSequenceReplayBuffer(capacity=4096, alpha=0.6, eta=0.9, seed=seed)

    for ep, rew in zip(episodes, shaped_rewards):
        T = ep["obs"].shape[0]
        h_states = np.zeros((T, net.hidden_dim), dtype=np.float64)
        c_states = np.zeros((T, net.hidden_dim), dtype=np.float64)
        segs = slice_episode_into_segments(
            obs=ep["obs"],
            actions=ep["actions"],
            rewards=rew,
            dones=ep["dones"],
            target_gains=np.zeros((T, 9), dtype=np.float64),
            optimal_actions=np.zeros((T,), dtype=np.int64),
            h_states=h_states,
            c_states=c_states,
            burn_in_steps=4,
            unroll_steps=4,
            n_step_td=3,
            stride=2,
            family=ep["regime"],
            seed=ep["seed"],
            trajectory_id=f"{ep['scenario']}_{ep['seed']}",
        )
        for seg in segs:
            replay.add(seg)

    adam_m = {k: np.zeros_like(v) for k, v in net.parameters().items()}
    adam_v = {k: np.zeros_like(v) for k, v in net.parameters().items()}
    for step_i in range(1, num_updates + 1):
        beta = min(1.0, 0.4 + 0.6 * step_i / num_updates)
        batch, idxs, is_w = replay.sample(batch_size=batch_size, beta=beta)
        accum = {k: np.zeros_like(v) for k, v in net.parameters().items()}
        td_list = []
        for seg, w_i in zip(batch, is_w):
            _loss, td_e, grads = compute_n_step_transformed_td_loss(
                online_net=net,
                target_net=target_mgr.target_net,
                segment=seg,
                burn_in_steps=4,
                unroll_steps=4,
                n_step_td=3,
                gamma=GAMMA,
                is_weight=float(w_i),
                gain_loss_weight=0.0,      # ZERO oracle gain supervision
                action_margin_weight=0.0,  # ZERO oracle action supervision
            )
            td_list.append(td_e)
            for k in accum:
                accum[k] += grads[k] / len(batch)
        replay.update_priorities(idxs, td_list)
        gnorm = float(np.sqrt(max(sum(float(np.sum(g * g)) for g in accum.values()), 0.0)))
        cscale = min(1.0, 5.0 / (gnorm + 1e-12))
        b1c = 1.0 - 0.9 ** step_i
        b2c = 1.0 - 0.999 ** step_i
        for k, param in net.parameters().items():
            g = accum[k] * cscale
            adam_m[k] = 0.9 * adam_m[k] + 0.1 * g
            adam_v[k] = 0.999 * adam_v[k] + 0.001 * (g * g)
            param -= lr * (adam_m[k] / b1c) / (np.sqrt(adam_v[k] / b2c) + 1e-8)
        target_mgr.step()
    return net


def eval_policy_on_test(
    test_meta: List[Tuple[str, int]],
    policy_kind: str,
    net: Optional[R2D2Network] = None,
    use_gains: bool = False,
) -> Dict[str, Any]:
    from training.environments.decoder_in_loop import sample_d3_circuit_window

    tot_fail, tot_rnd = 0, 0
    sc_fail = {s: 0 for s in SCENARIOS}
    sc_rnd = {s: 0 for s in SCENARIOS}
    per_traj: List[float] = []
    rews, sws, recals = [], [], []
    act_counts = np.zeros(6, dtype=np.int64)

    for sc, sd in test_meta:
        phys = sample_physical_noise_trajectory(family=FAM_MAP[sc], num_epochs=16, seed=sd)
        adapter = _StandaloneSyndromeLaplaceAdapter(temporal_beta=0.55)
        obs_builder = ObservationBuilder(max_config_age_epochs=16)
        ep_rng = np.random.default_rng(sd + 777)
        cur_win = sample_d3_circuit_window(
            ep_rng,
            phys["theta_z_seq"][0],
            phys["theta_x_seq"][0],
            window_rounds=256,
            readout_flip_prob=float(phys["readout_flip_seq"][0]),
            streak3_prob=float(phys["streak3_prob_seq"][0]),
        )
        post0 = adapter.step_from_syndrome_windows(cur_win["sx"], cur_win["sz"], recalibrate=False)
        obs = obs_builder.build_from_posterior_and_syndromes(
            post0, syndromes_x=cur_win["sx"], syndromes_z=cur_win["sz"]
        )["observation_82"].astype(np.float64)

        h = np.zeros(64, dtype=np.float64)
        c = np.zeros(64, dtype=np.float64)
        prev_a = 0
        tr_fail = 0
        ep_rew = 0.0
        for ep_k in range(16):
            gains = None
            if policy_kind == "static_prior_k3":
                act = 0
            elif policy_kind == "avid_eb_heuristic":
                max_pair = float(np.max(obs[9:21]))
                act = 4 if float(obs[79]) > 0.15 else (2 if max_pair > 0.035 else 1)
            else:
                assert net is not None
                out = net.step(obs, h, c)
                act = int(out["action_id"])
                if use_gains:
                    gains = np.asarray(out["qubit_gains"], dtype=np.float64)
                h, c = out["h_next"], out["c_next"]
            act_counts[act] += 1
            if ep_k > 0:
                sws.append(float(act != prev_a))
            spec = ACTION_DEFINITIONS[act]
            adapter.configure_from_action(float(spec["temporal_beta"]), recalibrate=bool(spec["recalibrate"]))
            post_a = adapter.step_from_syndrome_windows(
                cur_win["sx"], cur_win["sz"], recalibrate=bool(spec["recalibrate"])
            )
            pm = np.asarray(post_a["posterior_mean_21"], dtype=np.float64)
            g_mult = None if gains is None else np.clip(1.0 + gains, 0.72, 1.28)
            w_q78 = project_q78_weights_d3(
                qubit_p=pm[:9],
                alphas=pm[9:],
                pair_weight_scale=float(spec["pair_weight_scale"]),
                qubit_gains=g_mult if float(spec["pair_weight_scale"]) > 0.0 else None,
                fallback=bool(spec["fallback"]),
            )
            corr = decode_window_minsum_osd0_z(cur_win["sx"], w_q78=w_q78, bp_iterations=int(spec["bp_iterations"]))
            n_act = count_logical_z_failures(cur_win["err_z"], corr)
            n_stat = count_logical_z_failures(cur_win["err_z"], STATIC_LUT_Z[cur_win["sx"]])
            tr_fail += n_act
            ep_rew += float(
                compute_noise_aware_reward(
                    action_id=act,
                    qubit_gains=np.zeros(9) if gains is None else gains,
                    ler_action=float(n_act / 256.0),
                    ler_reference=float(n_stat / 256.0),
                    regime=str(phys["canonical_regime"]),
                    prev_action_id=prev_a,
                    in_burst=bool(phys["in_burst_seq"][ep_k]),
                    post_burst_recovery=bool(phys["post_burst_seq"][ep_k]),
                    is_corrupted=bool(phys["is_corrupted_seq"][ep_k]),
                )["reward/total_reward"]
            )
            recals.append(float(spec["recalibrate"]))
            obs_builder.record_action_update(config_changed=(act != prev_a))
            prev_a = act
            if ep_k < 15:
                cur_win = sample_d3_circuit_window(
                    ep_rng,
                    phys["theta_z_seq"][ep_k + 1],
                    phys["theta_x_seq"][ep_k + 1],
                    window_rounds=256,
                    readout_flip_prob=float(phys["readout_flip_seq"][ep_k + 1]),
                    streak3_prob=float(phys["streak3_prob_seq"][ep_k + 1]),
                )
                post_n = adapter.step_from_syndrome_windows(cur_win["sx"], cur_win["sz"], recalibrate=False)
                obs = obs_builder.build_from_posterior_and_syndromes(
                    post_n, syndromes_x=cur_win["sx"], syndromes_z=cur_win["sz"]
                )["observation_82"].astype(np.float64)
        tot_fail += tr_fail
        tot_rnd += 16 * 256
        sc_fail[sc] += tr_fail
        sc_rnd[sc] += 16 * 256
        per_traj.append(float(tr_fail / (16 * 256)))
        rews.append(ep_rew)

    return {
        "overall_z_ler": float(tot_fail / max(1, tot_rnd)),
        "stationary_ler": float(sc_fail["stationary"] / max(1, sc_rnd["stationary"])),
        "correlated_ler": float(sc_fail["correlated"] / max(1, sc_rnd["correlated"])),
        "burst_ler": float(sc_fail["burst"] / max(1, sc_rnd["burst"])),
        "drifting_ler": float(sc_fail["drifting"] / max(1, sc_rnd["drifting"])),
        "mean_ep_reward": float(np.mean(rews)),
        "switch_rate": float(np.mean(sws) if sws else 0.0),
        "recal_rate": float(np.mean(recals)),
        "per_traj": per_traj,
        "action_hist": [int(x) for x in act_counts],
    }


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_meta, test_meta = load_avid_dq_splits()
    print(f"[vr-ablation] Loaded train={len(train_meta)} test={len(test_meta)} trajectories")

    # Shared offline training episodes collected strictly on train split (2 rollouts per train traj = 96 episodes)
    rollout_rng = np.random.default_rng(20261226)
    train_eps: List[Dict[str, Any]] = []
    for eps_val in (0.65, 0.25):
        for sc, sd in train_meta:
            train_eps.append(collect_episode_rollout(sc, sd + int(eps_val * 1000), "explore_mixed", rollout_rng, epsilon=eps_val))
    print(f"[vr-ablation] Collected {len(train_eps)} shared train episodes in {time.monotonic() - t0:.1f}s")

    # Stage A target: discounted operational risk reduction (strictly non-leaky operational proxy!)
    ep_obs_all = [ep["ver_obs"][:-1] for ep in train_eps]
    ep_tgt_all: List[List[float]] = []
    for ep in train_eps:
        rp = ep["risk_proxy"]
        T = len(ep["actions"])
        tgts = [0.0] * T
        running = 0.0
        for t in range(T - 1, -1, -1):
            risk_drop = rp[t] - rp[t + 1]
            running = risk_drop + GAMMA * running
            tgts[t] = float(np.clip(running, -0.45, 0.45))
        ep_tgt_all.append(tgts)

    proc_2blk = FiveStageVerifierRewardProcessor(hidden_dim=32, num_graph_blocks=2, gamma=GAMMA, phi_max=0.50, seed=2026)
    proc_2blk.fit_and_freeze_potential(ep_obs_all, ep_tgt_all, l2=2.0)

    proc_1blk = FiveStageVerifierRewardProcessor(hidden_dim=32, num_graph_blocks=1, gamma=GAMMA, phi_max=0.50, seed=2026)
    proc_1blk.fit_and_freeze_potential(ep_obs_all, ep_tgt_all, l2=2.0)

    # Evaluate deterministic reference baselines on 32 held-out test trajectories
    frozen_ckpt = REPO_ROOT / "checkpoints" / "v2" / "r2d2_v2_trained.bin"
    frozen_net, _ = load_r2d2_checkpoint_bin(frozen_ckpt, expected_version=2)

    baselines: Dict[str, Dict[str, Any]] = {
        "static_prior_k3": eval_policy_on_test(test_meta, "static_prior_k3"),
        "avid_eb_heuristic": eval_policy_on_test(test_meta, "avid_eb_heuristic"),
        "r2d2_v2_frozen_82d": eval_policy_on_test(test_meta, "net", net=frozen_net, use_gains=True),
    }
    static_ov = baselines["static_prior_k3"]["overall_z_ler"]
    static_traj = baselines["static_prior_k3"]["per_traj"]

    arms = [
        ("arm0_dense_only", None, 0.0, 0.0),
        ("arm1_dense_plus_event", proc_2blk, 0.25, 0.0),
        ("arm2_dense_plus_pbrs_2blk", proc_2blk, 0.0, 0.40),
        ("arm3_full_5stage_2blk", proc_2blk, 0.25, 0.40),
        ("arm4_full_5stage_1blk", proc_1blk, 0.25, 0.40),
    ]

    arm_results: Dict[str, Any] = {}
    arm0_traj_mean: Optional[List[float]] = None
    rows: List[Dict[str, Any]] = []

    for name in ("static_prior_k3", "avid_eb_heuristic", "r2d2_v2_frozen_82d"):
        r = baselines[name]
        rows.append({
            "policy": name,
            "kind": "Baseline",
            "seeds": 1,
            "overall_z_ler_pct": round(100.0 * r["overall_z_ler"], 3),
            "std_z_ler_pct": 0.0,
            "rel_vs_static_pct": round(100.0 * (static_ov - r["overall_z_ler"]) / max(1e-9, static_ov), 2),
            "stationary_pct": round(100.0 * r["stationary_ler"], 3),
            "correlated_pct": round(100.0 * r["correlated_ler"], 3),
            "burst_pct": round(100.0 * r["burst_ler"], 3),
            "drifting_pct": round(100.0 * r["drifting_ler"], 3),
            "mean_ep_reward": round(r["mean_ep_reward"], 3),
            "switch_rate": round(r["switch_rate"], 4),
            "wilcoxon_p_vs_static": round(safe_wilcoxon(static_traj, r["per_traj"]), 6),
            "wilcoxon_p_vs_arm0": "",
            "mean_r_event": 0.0,
            "mean_f_pot": 0.0,
        })

    for arm_name, proc, ls, lp in arms:
        shaped_r, r_stats = shape_episodes_for_arm(train_eps, proc, lambda_s=ls, lambda_p=lp)
        seed_evals = []
        for sd in SEEDS:
            net = train_pure_rl_r2d2(train_eps, shaped_r, seed=sd, num_updates=160, batch_size=16, lr=0.0020)
            ev = eval_policy_on_test(test_meta, "net", net=net, use_gains=False)
            seed_evals.append(ev)
        mean_traj = np.mean([e["per_traj"] for e in seed_evals], axis=0).tolist()
        if arm_name == "arm0_dense_only":
            arm0_traj_mean = mean_traj
        ov_vals = [e["overall_z_ler"] for e in seed_evals]
        ov_mean = float(np.mean(ov_vals))
        p_vs_stat = safe_wilcoxon(static_traj, mean_traj)
        p_vs_arm0 = safe_wilcoxon(arm0_traj_mean, mean_traj) if arm0_traj_mean is not None else 1.0
        arm_results[arm_name] = {
            "lambda_s": ls,
            "lambda_p": lp,
            "graph_blocks": 0 if proc is None else proc.num_graph_blocks,
            "reward_stats": r_stats,
            "per_seed_overall_z_ler": [round(100.0 * v, 4) for v in ov_vals],
            "action_hist_seed0": seed_evals[0]["action_hist"],
        }
        rows.append({
            "policy": arm_name,
            "kind": f"Pure-RL (ls={ls}, lp={lp})",
            "seeds": len(SEEDS),
            "overall_z_ler_pct": round(100.0 * ov_mean, 3),
            "std_z_ler_pct": round(100.0 * float(np.std(ov_vals)), 3),
            "rel_vs_static_pct": round(100.0 * (static_ov - ov_mean) / max(1e-9, static_ov), 2),
            "stationary_pct": round(100.0 * float(np.mean([e["stationary_ler"] for e in seed_evals])), 3),
            "correlated_pct": round(100.0 * float(np.mean([e["correlated_ler"] for e in seed_evals])), 3),
            "burst_pct": round(100.0 * float(np.mean([e["burst_ler"] for e in seed_evals])), 3),
            "drifting_pct": round(100.0 * float(np.mean([e["drifting_ler"] for e in seed_evals])), 3),
            "mean_ep_reward": round(float(np.mean([e["mean_ep_reward"] for e in seed_evals])), 3),
            "switch_rate": round(float(np.mean([e["switch_rate"] for e in seed_evals])), 4),
            "wilcoxon_p_vs_static": round(p_vs_stat, 6),
            "wilcoxon_p_vs_arm0": round(p_vs_arm0, 6),
            "mean_r_event": r_stats["mean_r_event"],
            "mean_f_pot": r_stats["mean_f_pot"],
        })
        print(
            f"[vr-ablation] {arm_name:26s}: LER={100*ov_mean:.3f}% ± {100*np.std(ov_vals):.3f}% "
            f"(rel={100*(static_ov-ov_mean)/static_ov:+.2f}%, p_stat={p_vs_stat:.4f}, p_a0={p_vs_arm0:.4f}, "
            f"sw={np.mean([e['switch_rate'] for e in seed_evals]):.3f}, acts={seed_evals[0]['action_hist']})"
        )

    csv_p = OUT_DIR / "verifier_reward_ablation_scoreboard.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    summary = {
        "schema_version": "avid-verifier-reward-ablation-v1",
        "train_trajectories": len(train_meta),
        "test_trajectories": len(test_meta),
        "test_qec_rounds": len(test_meta) * 16 * 256,
        "shared_train_episodes": len(train_eps),
        "seeds": list(SEEDS),
        "gamma": GAMMA,
        "pure_td_only": True,
        "action_margin_weight": 0.0,
        "gain_loss_weight": 0.0,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "arms": arm_results,
        "rows": rows,
    }
    json_p = OUT_DIR / "verifier_reward_ablation_summary.json"
    json_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Five-Stage Verifier-Driven Sparse Reward — WP5 Track B2 Ablation Scoreboard",
        "",
        f"- **Dataset:** `avid-dq-v1.0.0` (`{len(train_meta)}` train / `{len(test_meta)}` strictly disjoint held-out test trajectories = `{len(test_meta)*16*256:,}` QEC rounds)",
        f"- **RL Protocol:** Pure-NumPy `R2D2Network` (82-D LSTM, 6 actions, `γ={GAMMA}`), **zero oracle supervision** (`action_margin_weight=0.0`, `gain_loss_weight=0.0`), `96` shared behavioral train episodes, `160` TD updates/arm, `3` training seeds `{list(SEEDS)}`, Stage A normalizer + ridge potential fitted **strictly on train** and frozen before Stage B.",
        f"- **Runtime:** `{summary['elapsed_seconds']:.1f}s` | **Boundary:** Simulation only (code-capacity `d=3` Q7.8 BP + OSD-0).",
        "",
        "| Policy | Kind | Z LER (mean ± std) | Rel vs Static | Stat | Corr | Burst | Drift | Ep Rew | Switch | `p` vs Static | `p` vs Arm 0 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        p0 = "—" if r["wilcoxon_p_vs_arm0"] == "" else f"{r['wilcoxon_p_vs_arm0']:.4g}"
        md.append(
            f"| `{r['policy']}` | {r['kind']} | {r['overall_z_ler_pct']:.3f}% ± {r['std_z_ler_pct']:.3f}% | "
            f"{r['rel_vs_static_pct']:+.2f}% | {r['stationary_pct']:.3f}% | {r['correlated_pct']:.3f}% | "
            f"{r['burst_pct']:.3f}% | {r['drifting_pct']:.3f}% | {r['mean_ep_reward']:.2f} | {r['switch_rate']:.3f} | "
            f"{r['wilcoxon_p_vs_static']:.4g} | {p0} |"
        )
    md_p = OUT_DIR / "VERIFIER_REWARD_ABLATION_REPORT.md"
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")

    man = {
        "schema_version": "avid-verifier-reward-ablation-manifest-v1",
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in (csv_p, json_p, md_p)
        },
    }
    (OUT_DIR / "sha256_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"[vr-ablation] Done in {summary['elapsed_seconds']:.1f}s -> {OUT_DIR}")
    print(f"[vr-ablation] summary sha256={man['files'][json_p.name]['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
