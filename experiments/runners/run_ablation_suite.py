"""
Full AVID V4 Ablation Suite (E0-E9):
Compares on IDENTICAL seeded trajectories (zero ground-truth leakage online):
  1. static_baseline
  2. syndrome_only_estimator
  3. control_informed_estimator
  4. q_learning_syndrome_only   vs   q_learning_control_informed
  5. r2d2_graph_syndrome_only   vs   r2d2_graph_control_informed
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from avid.layer2.adaptation.adaptation_controller import propose_and_commit_weights
from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from avid.layer2.adaptation.shadow_bank_manager import ShadowBankManager
from avid.layer2.estimation.noise_parameter_estimator import estimate_noise_parameters
from avid.layer2.observation.graph_observation_builder import build_graph_observation
from avid.layer2.observation.observation_aligner import align_episode_observations
from avid.layer2.policy.adaptation_action_space import Q_BASELINE_ACTIONS, Q_BASELINE_TO_REGIME
from avid.layer2.policy.q_learning_baseline import TabularQLearningBaseline, discretize_observation
from avid.layer2.policy.r2d2_agent import R2D2GraphAgent
from experiments.evaluation.adaptation_metrics import summarize_commit_log
from experiments.evaluation.logical_error_evaluator import evaluate_decoded_episode
from experiments.evaluation.mechanism_attribution import compute_mechanism_attribution
from experiments.runners.run_noise_regime_experiment import run_noise_regime_episodes
from simulation.reference.code_model.code_registry import load_code_profile


def run_v4_ablation(
    *,
    distance: int,
    calibration_json: str,
    train_seeds: tuple[int, ...] = (2026, 2027),
    eval_seeds: tuple[int, ...] = (3026, 3027, 3028),
    rounds: int = 3,
    shots: int = 64,
) -> Dict[str, Any]:
    profile = load_code_profile(distance)
    train_eps = run_noise_regime_episodes(
        distance=distance, calibration_json=calibration_json, seeds=train_seeds, rounds=rounds, shots=shots
    )
    eval_eps = run_noise_regime_episodes(
        distance=distance, calibration_json=calibration_json, seeds=eval_seeds, rounds=rounds, shots=shots
    )

    # 1. Estimator comparison (syndrome-only vs control-informed) + Static vs Adaptive LER
    true_regs = []
    pred_syn = []
    pred_ctrl = []
    static_z, adapt_syn_z, adapt_ctrl_z = [], [], []
    sb_ctrl = ShadowBankManager(probs_to_q7_8_vector(np.full(profile.n_data, 0.01)))
    sb_syn = ShadowBankManager(probs_to_q7_8_vector(np.full(profile.n_data, 0.01)))
    w_static = probs_to_q7_8_vector(np.full(profile.n_data, 0.01))

    for ep in eval_eps:
        true_regs.append(ep.truth_eval_only["true_regime"])
        al_syn = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=False)
        al_ctrl = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=True)
        est_s = estimate_noise_parameters(al_syn[-1])
        est_c = estimate_noise_parameters(al_ctrl[-1])
        pred_syn.append(est_s.predicted_regime)
        pred_ctrl.append(est_c.predicted_regime)

        _, w_s = propose_and_commit_weights(est_s, sb_syn, profile.n_data, confidence=0.8)
        _, w_c = propose_and_commit_weights(est_c, sb_ctrl, profile.n_data, confidence=0.8)

        l_out = ep.truth_eval_only["logical_outcomes"]
        static_z.append(evaluate_decoded_episode(profile, ep.syndrome_inference_dict, l_out, w_static)["z_ler"])
        adapt_syn_z.append(evaluate_decoded_episode(profile, ep.syndrome_inference_dict, l_out, w_s)["z_ler"])
        adapt_ctrl_z.append(evaluate_decoded_episode(profile, ep.syndrome_inference_dict, l_out, w_c)["z_ler"])

    # 2. Tabular Q-learning baseline: o^A = S_t vs o^B = (S_t, Z_t)
    ql_syn = TabularQLearningBaseline(seed=2026)
    ql_ctrl = TabularQLearningBaseline(seed=2026)
    for _ in range(10):
        for ep in train_eps:
            al_c = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=True)
            det = float(0.5 * (al_c[-1].syndrome_features[2] + al_c[-1].syndrome_features[3]))
            z_feat = float(al_c[-1].control_features[4])  # delivered/cmd ratio proxy
            s_a = discretize_observation(det, None)
            s_b = discretize_observation(det, abs(z_feat - 1.0) * 10.0)
            # Offline evaluation-only reward for mechanism classification
            treg = ep.truth_eval_only["true_regime"]
            for agent, st in ((ql_syn, s_a), (ql_ctrl, s_b)):
                act = agent.select_action(st, explore=True)
                rew = 1.0 if Q_BASELINE_TO_REGIME[Q_BASELINE_ACTIONS[act]] == treg else -0.5
                agent.update(st, act, rew, st, done=True)

    ql_pred_syn, ql_pred_ctrl = [], []
    for ep in eval_eps:
        al_c = align_episode_observations(ep.syndrome_inference_dict, ep.control_summary_by_round, enable_control=True)
        det = float(0.5 * (al_c[-1].syndrome_features[2] + al_c[-1].syndrome_features[3]))
        z_feat = float(al_c[-1].control_features[4])
        ql_pred_syn.append(Q_BASELINE_TO_REGIME[Q_BASELINE_ACTIONS[ql_syn.select_action(discretize_observation(det, None))]])
        ql_pred_ctrl.append(Q_BASELINE_TO_REGIME[Q_BASELINE_ACTIONS[ql_ctrl.select_action(discretize_observation(det, abs(z_feat - 1.0) * 10.0))]])

    # 3. R2D2 recurrent graph agent: syndrome-only vs control-informed
    r2_syn = R2D2GraphAgent(seed=2026)
    r2_ctrl = R2D2GraphAgent(seed=2026)
    for _ in range(6):
        for ep in train_eps:
            treg = ep.truth_eval_only["true_regime"]
            target_id = {"R_S": 0, "R_P": 1, "R_B": 4}[treg]
            for agent, use_c in ((r2_syn, False), (r2_ctrl, True)):
                agent.reset_episode()
                for r in range(rounds):
                    h_prev = agent.h.copy()
                    g = build_graph_observation(profile, ep.syndrome_inference_dict, ep.control_summary_by_round.get(r), round_index=r, enable_control=use_c)
                    dec = agent.select_action(g, explore=True)
                    rew = 1.0 if dec.action_id == target_id else -0.4
                    agent.update(h_prev, dec.action_id, rew, agent.h, done=(r == rounds - 1))

    r2_pred_syn, r2_pred_ctrl = [], []
    id_to_reg = {0: "R_S", 1: "R_P", 2: "R_S", 3: "R_S", 4: "R_B"}
    for ep in eval_eps:
        for agent, use_c, bag in ((r2_syn, False, r2_pred_syn), (r2_ctrl, True, r2_pred_ctrl)):
            agent.reset_episode()
            dec = None
            for r in range(rounds):
                g = build_graph_observation(profile, ep.syndrome_inference_dict, ep.control_summary_by_round.get(r), round_index=r, enable_control=use_c)
                dec = agent.select_action(g, explore=False)
            bag.append(id_to_reg[dec.action_id])

    return {
        "schema_version": "v4.0.0",
        "distance": distance,
        "execution_class": "hardware-informed simulation (no IBM Runtime)",
        "n_train_episodes": len(train_eps),
        "n_eval_episodes": len(eval_eps),
        "n_eval_independent_seeds": len(eval_seeds),
        "shots_per_episode": shots,
        "rounds": rounds,
        "estimator_syndrome_only_attribution": compute_mechanism_attribution(true_regs, pred_syn),
        "estimator_control_informed_attribution": compute_mechanism_attribution(true_regs, pred_ctrl),
        "q_learning_syndrome_only_attribution": compute_mechanism_attribution(true_regs, ql_pred_syn),
        "q_learning_control_informed_attribution": compute_mechanism_attribution(true_regs, ql_pred_ctrl),
        "r2d2_syndrome_only_attribution": compute_mechanism_attribution(true_regs, r2_pred_syn),
        "r2d2_control_informed_attribution": compute_mechanism_attribution(true_regs, r2_pred_ctrl),
        "decoder_z_ler_means": {
            "static_baseline": float(np.mean(static_z)),
            "adaptive_syndrome_only": float(np.mean(adapt_syn_z)),
            "adaptive_control_informed": float(np.mean(adapt_ctrl_z)),
        },
        "shadow_bank_commits_syndrome_only": summarize_commit_log(sb_syn.commit_log),
        "shadow_bank_commits_control_informed": summarize_commit_log(sb_ctrl.commit_log),
    }


def write_v4_ablation_report(out_path: str | Path, result: Dict[str, Any]) -> str:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    enc = (json.dumps(result, indent=2) + "\n").encode("utf-8")
    p.write_bytes(enc)
    return hashlib.sha256(enc).hexdigest()
