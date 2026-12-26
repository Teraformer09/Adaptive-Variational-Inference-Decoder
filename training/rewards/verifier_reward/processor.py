"""End-to-end Five-Stage Verifier-Driven Sparse Reward Processor (NumPy, PBRS-safe)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from training.rewards.verifier_reward.graph_topology import build_initial_verifier_graph
from training.rewards.verifier_reward.layer1_evidence import EvidenceEncoder
from training.rewards.verifier_reward.layer2_typed_graph import TypedVerifierGraphEncoder
from training.rewards.verifier_reward.layer3_agreement import CrossVerifierAgreement
from training.rewards.verifier_reward.layer4_temporal import TemporalRegimeAggregator
from training.rewards.verifier_reward.layer5_reward_head import BoundedPotentialAndEventHead
from training.rewards.verifier_reward.schema import (
    FEATURE_DIM,
    FEATURE_INDEX,
    NUM_NODES,
    NUM_RELATIONS,
    VerifierObservation,
)


class FiveStageVerifierRewardProcessor:
    """Sits beside R2D2's dense reward without modifying the 82-D policy network."""

    def __init__(
        self,
        hidden_dim: int = 32,
        num_graph_blocks: int = 2,
        gamma: float = 0.96,
        phi_max: float = 0.50,
        lambda_s: float = 0.25,
        lambda_p: float = 0.40,
        disagreement_tau: float = 8.0,
        reward_clip: float = 2.0,
        seed: int = 2026,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.num_graph_blocks = int(num_graph_blocks)
        self.stage1 = EvidenceEncoder(
            feature_dim=FEATURE_DIM,
            hidden_dim=hidden_dim,
            num_verifier_types=NUM_NODES,
            seed=seed + 1,
        )
        self.stage2 = TypedVerifierGraphEncoder(
            hidden_dim=hidden_dim,
            num_relations=NUM_RELATIONS,
            num_blocks=num_graph_blocks,
            seed=seed + 2,
        )
        self.stage3 = CrossVerifierAgreement(hidden_dim=hidden_dim, seed=seed + 3)
        self.stage4 = TemporalRegimeAggregator(hidden_dim=hidden_dim, regime_dim=5, seed=seed + 4)
        self.stage5 = BoundedPotentialAndEventHead(
            hidden_dim=hidden_dim,
            phi_max=phi_max,
            gamma=gamma,
            lambda_s=lambda_s,
            lambda_p=lambda_p,
            disagreement_tau=disagreement_tau,
            reward_clip=reward_clip,
            seed=seed + 5,
        )
        self._graph_cache: Dict[int, np.ndarray] = {}

    def _graph(self, batch_size: int) -> np.ndarray:
        if batch_size not in self._graph_cache:
            self._graph_cache[batch_size] = build_initial_verifier_graph(batch_size)
        return self._graph_cache[batch_size]

    def fit_normalizer(self, train_obs: List[VerifierObservation]) -> None:
        feats = np.concatenate([o.features for o in train_obs], axis=0)
        fmask = np.concatenate([o.feat_mask for o in train_obs], axis=0)
        self.stage1.normalizer.fit(feats, feat_mask=fmask)

    def encode_state(
        self,
        obs: VerifierObservation,
        mem_prev: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run Stages 1-4 returning (z4 [B, H], mem_next [B, H], disagreement_scalar)."""
        h1 = self.stage1.forward(
            obs.features,
            obs.verifier_type,
            node_mask=obs.node_mask,
            feat_mask=obs.feat_mask,
        )
        adj = self._graph(obs.features.shape[0])
        h2 = self.stage2.forward(h1, adj, node_mask=obs.node_mask)
        z3, _w, delta_t = self.stage3.forward(h2, node_mask=obs.node_mask)
        z4, mem_next = self.stage4.forward(z3, obs.regime_vec, mem_prev=mem_prev)
        return z4, mem_next, float(delta_t[0])

    def fit_and_freeze_potential(
        self,
        train_episodes_obs: List[List[VerifierObservation]],
        train_episodes_targets: List[List[float]],
        l2: float = 1.0,
    ) -> None:
        """Stage A: Fit normalizer + ridge potential head strictly on training split, then freeze."""
        flat_obs = [o for ep in train_episodes_obs for o in ep]
        self.fit_normalizer(flat_obs)
        zs: List[np.ndarray] = []
        ys: List[float] = []
        for ep_obs, ep_tgt in zip(train_episodes_obs, train_episodes_targets):
            mem = self.stage4.init_state(1)
            for obs, tgt in zip(ep_obs, ep_tgt):
                z4, mem, _ = self.encode_state(obs, mem_prev=mem)
                zs.append(z4[0])
                ys.append(float(tgt))
        self.stage5.fit_potential_ridge(np.stack(zs), np.asarray(ys, dtype=np.float64), l2=l2)
        self.stage5.freeze()

    def step_reward(
        self,
        *,
        r_dense: float,
        obs_curr: VerifierObservation,
        obs_next: VerifierObservation,
        mem_curr: Optional[np.ndarray],
        done: bool,
        starved: bool = False,
        burst_recovered: bool = False,
        unvetoed_alias_flag: bool = False,
    ) -> Tuple[Dict[str, float], np.ndarray]:
        """Compute combined reward for transition (s_t, a_t, s_{t+1}) and return mem_mid for exact PBRS telescoping."""
        z4_curr, mem_mid, _ = self.encode_state(obs_curr, mem_prev=mem_curr)
        phi_curr = float(self.stage5.potential(z4_curr, done=False)[0])

        z4_next, _mem_next, delta_next = self.encode_state(obs_next, mem_prev=mem_mid)
        phi_next = float(self.stage5.potential(z4_next, done=done)[0])

        risk_delta = float(obs_next.features[0, 0, FEATURE_INDEX["risk_delta"]])
        commit_valid = float(obs_next.features[0, 1, FEATURE_INDEX["commit_valid"]])
        r_event = self.stage5.sparse_event_reward(
            risk_delta=risk_delta,
            commit_valid=commit_valid,
            starved=starved,
            disagreement_scalar=delta_next,
            burst_recovered=burst_recovered,
            unvetoed_alias_flag=unvetoed_alias_flag,
        )
        out = self.stage5.combine(
            r_dense=r_dense,
            phi_curr=phi_curr,
            phi_next=phi_next,
            done=done,
            r_event=r_event,
        )
        out["disagreement_scalar"] = float(delta_next)
        return out, mem_mid
