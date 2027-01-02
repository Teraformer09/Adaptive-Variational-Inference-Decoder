"""
Faithful Control-Informed Recurrent R2D2 Agent (AVID V4.2 — pure NumPy).

Implements:
  - Trainable online GRU graph encoder + linear Q-head
  - Separate frozen target network (synced periodically via hard/soft update)
  - Prioritized episode sequence replay with burn-in & padding masks
  - Double Q-learning n-step return targets with IS weights & gradient clipping
  - Deterministic checkpoint save/load + training telemetry diagnostics
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from avid.layer2.observation.graph_observation_builder import TypedGraphObservation
from avid.layer2.policy.adaptation_action_space import ACTIONS, N_ACTIONS
from avid.layer2.policy.recurrent_graph_encoder import RecurrentGraphEncoder, pool_typed_graph
from avid.layer2.policy.replay_buffer import EpisodeRecord, PrioritizedSequenceReplayBuffer, ReplayTransition, SequenceReplayBuffer


@dataclass(frozen=True)
class PolicyDecision:
    action_id: int
    action_name: str
    q_values: np.ndarray
    confidence: float
    used_control_context: bool


class R2D2GraphAgent:
    def __init__(
        self,
        *,
        hidden_dim: int = 16,
        lr: float = 0.03,
        gamma: float = 0.90,
        epsilon: float = 0.15,
        n_step: int = 1,
        grad_clip: float = 5.0,
        target_update_interval: int = 20,
        seed: int = 2026,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.n_step = max(1, int(n_step))
        self.grad_clip = float(grad_clip)
        self.target_update_interval = max(1, int(target_update_interval))
        self.seed = int(seed)

        # Online network
        self.encoder = RecurrentGraphEncoder(input_dim=30, hidden_dim=hidden_dim, seed=seed)
        self.W_q = np.zeros((N_ACTIONS, hidden_dim), dtype=np.float64)
        self.b_q = np.zeros(N_ACTIONS, dtype=np.float64)

        # Frozen target network (strictly isolated from online gradient updates)
        self.target_encoder = RecurrentGraphEncoder(input_dim=30, hidden_dim=hidden_dim, seed=seed)
        self.target_encoder.copy_from(self.encoder)
        self.target_W_q = self.W_q.copy()
        self.target_b_q = self.b_q.copy()

        self.rng = np.random.default_rng(seed)
        self.replay = SequenceReplayBuffer()
        self.seq_replay = PrioritizedSequenceReplayBuffer()
        self.h = self.encoder.init_hidden()
        self.train_steps = 0
        self.action_counts = np.zeros(N_ACTIONS, dtype=np.int64)
        self.last_metrics: Dict[str, float] = {"loss": 0.0, "mean_abs_td": 0.0, "entropy": 0.0}

    def sync_target_network(self, *, tau: float = 1.0) -> None:
        """Hard copy (tau=1.0) or Polyak soft update (0 < tau < 1)."""
        t = float(np.clip(tau, 0.0, 1.0))
        if t >= 1.0:
            self.target_encoder.copy_from(self.encoder)
            self.target_W_q = self.W_q.copy()
            self.target_b_q = self.b_q.copy()
        else:
            self.target_encoder.Wz = (1.0 - t) * self.target_encoder.Wz + t * self.encoder.Wz
            self.target_encoder.Wr = (1.0 - t) * self.target_encoder.Wr + t * self.encoder.Wr
            self.target_encoder.Wh = (1.0 - t) * self.target_encoder.Wh + t * self.encoder.Wh
            self.target_W_q = (1.0 - t) * self.target_W_q + t * self.W_q
            self.target_b_q = (1.0 - t) * self.target_b_q + t * self.b_q

    def reset_episode(self) -> None:
        self.h = self.encoder.init_hidden()

    def q_values_from_hidden(self, h: np.ndarray, *, use_target: bool = False) -> np.ndarray:
        if use_target:
            return self.target_W_q @ h + self.target_b_q
        return self.W_q @ h + self.b_q

    def select_action(
        self,
        obs: TypedGraphObservation,
        *,
        explore: bool = False,
    ) -> PolicyDecision:
        x = pool_typed_graph(obs)
        self.h = self.encoder.step(x, self.h)
        q = self.q_values_from_hidden(self.h)
        if explore and self.rng.random() < self.epsilon:
            aid = int(self.rng.integers(0, N_ACTIONS))
        else:
            aid = int(np.argmax(q))
        self.action_counts[aid] += 1
        z = q - np.max(q)
        probs = np.exp(z) / np.sum(np.exp(z))
        ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
        self.last_metrics["entropy"] = ent
        return PolicyDecision(
            action_id=aid,
            action_name=ACTIONS[aid],
            q_values=q.copy(),
            confidence=float(probs[aid]),
            used_control_context=(obs.control_valid > 0.5),
        )

    def store_episode(self, ep: EpisodeRecord) -> None:
        self.seq_replay.add_episode(ep)

    def train_on_sequences(
        self,
        *,
        batch_size: int = 4,
        burn_in: int = 1,
        learn_len: int = 2,
        seed: int = 0,
    ) -> Dict[str, float]:
        """Faithful Double-Q n-step sequence update with burn-in, IS weights, BPTT & grad clip."""
        batch = self.seq_replay.sample_sequences(batch_size, burn_in=burn_in, learn_len=learn_len, seed=seed)
        if not batch:
            return {"loss": 0.0, "mean_abs_td": 0.0, "updates": 0.0}

        total_g_Wz = np.zeros_like(self.encoder.Wz)
        total_g_Wr = np.zeros_like(self.encoder.Wr)
        total_g_Wh = np.zeros_like(self.encoder.Wh)
        total_g_Wq = np.zeros_like(self.W_q)
        total_g_bq = np.zeros_like(self.b_q)
        losses: List[float] = []
        abs_tds: List[float] = []

        for seq in batch:
            T = seq.observations.shape[0]
            h_on = seq.init_hidden.copy()
            h_tgt = seq.init_hidden.copy()
            caches = []
            h_on_hist = []
            h_tgt_hist = []
            for t in range(T):
                h_on, c_on = self.encoder.step_with_cache(seq.observations[t], h_on)
                h_tgt = self.target_encoder.step(seq.observations[t], h_tgt)
                caches.append(c_on)
                h_on_hist.append(h_on)
                h_tgt_hist.append(h_tgt)

            dh_list = [np.zeros(self.hidden_dim, dtype=np.float64) for _ in range(T)]
            seq_max_td = 0.0
            for t in range(T):
                if not seq.learn_mask[t]:
                    continue
                # n-step return + Double Q bootstrap
                G = 0.0
                disc = 1.0
                bootstrap_idx: Optional[int] = None
                for k in range(self.n_step):
                    tk = t + k
                    if tk >= T:
                        break
                    G += disc * float(seq.rewards[tk])
                    disc *= self.gamma
                    if seq.dones[tk]:
                        bootstrap_idx = None
                        break
                    bootstrap_idx = tk + 1
                if bootstrap_idx is not None and bootstrap_idx < T:
                    # Action selected by ONLINE network, evaluated by TARGET network (Double-Q!)
                    a_star = int(np.argmax(self.q_values_from_hidden(h_on_hist[bootstrap_idx], use_target=False)))
                    q_next = float(self.q_values_from_hidden(h_tgt_hist[bootstrap_idx], use_target=True)[a_star])
                    G += disc * q_next

                act = int(seq.actions[t])
                q_cur = float(self.q_values_from_hidden(h_on_hist[t], use_target=False)[act])
                td = q_cur - G  # d(0.5 * td^2) / dq = td
                w_is = float(seq.is_weight)
                losses.append(0.5 * w_is * td * td)
                abs_tds.append(abs(td))
                seq_max_td = max(seq_max_td, abs(td))

                total_g_Wq[act] += w_is * td * h_on_hist[t]
                total_g_bq[act] += w_is * td
                dh_list[t] += w_is * td * self.W_q[act]

            # BPTT backwards through learn + burn-in steps (stop grad at burn-in boundary!)
            dh_carry = np.zeros(self.hidden_dim, dtype=np.float64)
            for t in reversed(range(T)):
                if seq.burn_in_mask[t]:
                    break
                dh_total = dh_list[t] + dh_carry
                dh_carry, grads = self.encoder.backward_step(dh_total, caches[t])
                total_g_Wz += grads["Wz"]
                total_g_Wr += grads["Wr"]
                total_g_Wh += grads["Wh"]

            self.seq_replay.update_priority(seq.buffer_index, seq_max_td)

        # Global L2 gradient clipping
        scale = 1.0 / max(len(batch), 1)
        all_grads = [total_g_Wz * scale, total_g_Wr * scale, total_g_Wh * scale, total_g_Wq * scale, total_g_bq * scale]
        norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in all_grads)))
        clip_scale = min(1.0, self.grad_clip / max(norm, 1e-12))

        self.encoder.Wz -= self.lr * clip_scale * all_grads[0]
        self.encoder.Wr -= self.lr * clip_scale * all_grads[1]
        self.encoder.Wh -= self.lr * clip_scale * all_grads[2]
        self.W_q -= self.lr * clip_scale * all_grads[3]
        self.b_q -= self.lr * clip_scale * all_grads[4]

        self.train_steps += 1
        if self.train_steps % self.target_update_interval == 0:
            self.sync_target_network(tau=1.0)

        metrics = {
            "loss": float(np.mean(losses)) if losses else 0.0,
            "mean_abs_td": float(np.mean(abs_tds)) if abs_tds else 0.0,
            "grad_norm": norm,
            "replay_occupancy": float(len(self.seq_replay)),
            "train_steps": float(self.train_steps),
        }
        self.last_metrics.update(metrics)
        return metrics

    def update(self, h_prev: np.ndarray, action_id: int, reward: float, h_next: np.ndarray, done: bool) -> float:
        """Legacy 1-step online update retained for backwards compatibility."""
        q_cur = self.q_values_from_hidden(h_prev)[action_id]
        target = reward if done else (reward + self.gamma * float(np.max(self.q_values_from_hidden(h_next, use_target=True))))
        td_err = float(target - q_cur)
        self.W_q[action_id] += self.lr * td_err * h_prev
        self.b_q[action_id] += self.lr * td_err
        self.replay.add(ReplayTransition(obs_vec=h_prev.copy(), action_id=action_id, reward=reward, next_obs_vec=h_next.copy(), done=done))
        return td_err

    def save_checkpoint(self, path: str | Path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "v4.2.0",
            "hidden_dim": self.hidden_dim,
            "train_steps": self.train_steps,
            "encoder": {k: v.tolist() for k, v in self.encoder.state_dict().items()},
            "W_q": self.W_q.tolist(),
            "b_q": self.b_q.tolist(),
            "target_encoder": {k: v.tolist() for k, v in self.target_encoder.state_dict().items()},
            "target_W_q": self.target_W_q.tolist(),
            "target_b_q": self.target_b_q.tolist(),
        }
        raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        p.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def load_checkpoint(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema_version") != "v4.2.0":
            raise ValueError(f"Unsupported checkpoint schema_version: {data.get('schema_version')!r}")
        self.train_steps = int(data["train_steps"])
        self.encoder.load_state_dict(data["encoder"])
        self.W_q = np.asarray(data["W_q"], dtype=np.float64).copy()
        self.b_q = np.asarray(data["b_q"], dtype=np.float64).copy()
        self.target_encoder.load_state_dict(data["target_encoder"])
        self.target_W_q = np.asarray(data["target_W_q"], dtype=np.float64).copy()
        self.target_b_q = np.asarray(data["target_b_q"], dtype=np.float64).copy()
