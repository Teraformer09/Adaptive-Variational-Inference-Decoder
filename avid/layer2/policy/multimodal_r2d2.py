"""Multimodal Recurrent Dueling Double-Q LSTM R2D2 Agent (AVID V4.3 — pure NumPy).

Architecture:
  - Node encoder (tanh linear) over X_t^(q) in R^(n x 9) -> mean pool
  - Edge encoder (tanh linear) over X_t^(e) in R^(m x 7) -> mean pool
  - Syndrome + Global fusion -> fused embedding z_t
  - LSTM recurrent cell (f, i, o, g gates, hidden h_t, cell c_t) with BPTT
  - Dueling Double-Q head: Q(h_t, a) = V(h_t) + (A(h_t, a) - mean_a' A(h_t, a'))
  - Separate frozen target network synced periodically
  - Prioritized episode sequence replay with burn-in mask & gradient clipping
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from avid.layer2.observation.multimodal_observation import (
    EDGE_FEATURE_DIM,
    GLOBAL_DIM,
    NODE_FEATURE_DIM,
    SYNDROME_DIM,
    MultimodalObservation,
)

MULTIMODAL_ACTIONS: Tuple[str, ...] = (
    "update_single",
    "update_pair",
    "tune_estimator",
    "tune_decoder",
    "safe_hold",
    "reconfig_request",
)
N_MM_ACTIONS = len(MULTIMODAL_ACTIONS)


@dataclass(frozen=True)
class MMEpisodeRecord:
    episode_id: str
    seed: int
    fused_inputs: np.ndarray     # pre-stacked raw summaries (T, input_dim) OR raw arrays
    node_seq: List[np.ndarray]
    edge_seq: List[np.ndarray]
    syn_seq: List[np.ndarray]
    glob_seq: List[np.ndarray]
    actions: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))


class _MultimodalLSTMNet:
    """Trainable Node/Edge encoder + LSTM + Dueling Q-head (analytic gradients)."""

    def __init__(self, *, emb_dim: int = 8, hidden_dim: int = 16, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.fused_dim = emb_dim + emb_dim + SYNDROME_DIM + GLOBAL_DIM  # 32

        def _init(shape: Tuple[int, ...], s: float = 0.25) -> np.ndarray:
            return rng.normal(0.0, s, shape).astype(np.float64)

        self.W_node = _init((emb_dim, NODE_FEATURE_DIM))
        self.W_edge = _init((emb_dim, EDGE_FEATURE_DIM))
        # Combined LSTM gates [f, i, o, g]
        self.W_lstm = _init((4 * hidden_dim, self.fused_dim + hidden_dim), 0.2)
        self.b_lstm = np.zeros(4 * hidden_dim, dtype=np.float64)
        self.b_lstm[:hidden_dim] = 1.0  # forget gate bias init for stability
        # Dueling head: V(h) and A(h, a)
        self.W_val = _init((1, hidden_dim), 0.15)
        self.b_val = np.zeros(1, dtype=np.float64)
        self.W_adv = _init((N_MM_ACTIONS, hidden_dim), 0.15)
        self.b_adv = np.zeros(N_MM_ACTIONS, dtype=np.float64)

    def copy_from(self, other: "_MultimodalLSTMNet") -> None:
        for k in ("W_node", "W_edge", "W_lstm", "b_lstm", "W_val", "b_val", "W_adv", "b_adv"):
            setattr(self, k, getattr(other, k).copy())

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {k: getattr(self, k).copy() for k in ("W_node", "W_edge", "W_lstm", "b_lstm", "W_val", "b_val", "W_adv", "b_adv")}

    def load_state_dict(self, sd: Dict[str, object]) -> None:
        for k in ("W_node", "W_edge", "W_lstm", "b_lstm", "W_val", "b_val", "W_adv", "b_adv"):
            setattr(self, k, np.asarray(sd[k], dtype=np.float64).copy())

    def step(
        self,
        nodes: np.ndarray,
        edges: np.ndarray,
        syn: np.ndarray,
        glob: np.ndarray,
        h_prev: np.ndarray,
        c_prev: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        # Mean-pooled node & edge embeddings (supports variable d=3 / d=5 sizes!)
        n_bar = nodes.mean(axis=0) if nodes.size else np.zeros(NODE_FEATURE_DIM, dtype=np.float64)
        e_bar = edges.mean(axis=0) if edges.size else np.zeros(EDGE_FEATURE_DIM, dtype=np.float64)
        hn = np.tanh(self.W_node @ n_bar)
        he = np.tanh(self.W_edge @ e_bar)
        z = np.concatenate([hn, he, syn, glob], axis=0)

        xh = np.concatenate([z, h_prev], axis=0)
        gates = self.W_lstm @ xh + self.b_lstm
        H = self.hidden_dim
        f = _sigmoid(gates[:H])
        i = _sigmoid(gates[H : 2 * H])
        o = _sigmoid(gates[2 * H : 3 * H])
        g = np.tanh(gates[3 * H :])
        c_next = f * c_prev + i * g
        tc = np.tanh(c_next)
        h_next = o * tc

        v = float((self.W_val @ h_next + self.b_val)[0])
        adv = self.W_adv @ h_next + self.b_adv
        q = v + (adv - np.mean(adv))

        cache = {
            "n_bar": n_bar, "e_bar": e_bar, "hn": hn, "he": he,
            "xh": xh, "h_prev": h_prev, "c_prev": c_prev,
            "f": f, "i": i, "o": o, "g": g, "tc": tc, "h_next": h_next,
        }
        return q, h_next, c_next, cache

    def backward_step(
        self,
        dq: np.ndarray,
        dh_carry: np.ndarray,
        dc_carry: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        # Dueling Q backward: Q = V + A - mean(A)
        dv = float(np.sum(dq))
        da = dq - np.mean(dq)
        h_next = cache["h_next"]
        dW_val = dv * h_next.reshape(1, -1)
        db_val = np.array([dv], dtype=np.float64)
        dW_adv = np.outer(da, h_next)
        db_adv = da.copy()

        dh = dh_carry + (self.W_val.T.ravel() * dv) + (self.W_adv.T @ da)
        tc, f, i, o, g = cache["tc"], cache["f"], cache["i"], cache["o"], cache["g"]
        c_prev, xh = cache["c_prev"], cache["xh"]

        do = dh * tc
        dc = dc_carry + dh * o * (1.0 - tc * tc)
        df = dc * c_prev
        di = dc * g
        dg = dc * i
        dc_prev = dc * f

        d_gates = np.concatenate(
            [df * f * (1.0 - f), di * i * (1.0 - i), do * o * (1.0 - o), dg * (1.0 - g * g)],
            axis=0,
        )
        dW_lstm = np.outer(d_gates, xh)
        db_lstm = d_gates.copy()
        dxh = self.W_lstm.T @ d_gates
        dh_prev = dxh[self.fused_dim :]
        dz = dxh[: self.fused_dim]

        E = self.emb_dim
        dhn = dz[:E] * (1.0 - cache["hn"] * cache["hn"])
        dhe = dz[E : 2 * E] * (1.0 - cache["he"] * cache["he"])
        dW_node = np.outer(dhn, cache["n_bar"])
        dW_edge = np.outer(dhe, cache["e_bar"])

        return dh_prev, dc_prev, {
            "W_node": dW_node, "W_edge": dW_edge, "W_lstm": dW_lstm, "b_lstm": db_lstm,
            "W_val": dW_val, "b_val": db_val, "W_adv": dW_adv, "b_adv": db_adv,
        }


class MultimodalR2D2Agent:
    """AVID V4.3 Dueling Double-Q LSTM R2D2 Agent supporting S / SC / SCN ablations."""

    def __init__(
        self,
        *,
        mode: str = "SCN",
        hidden_dim: int = 16,
        lr: float = 0.015,
        gamma: float = 0.90,
        epsilon: float = 0.20,
        grad_clip: float = 5.0,
        target_update_interval: int = 10,
        seed: int = 2026,
    ) -> None:
        self.mode = mode
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.grad_clip = float(grad_clip)
        self.target_update_interval = max(1, int(target_update_interval))
        self.online = _MultimodalLSTMNet(hidden_dim=hidden_dim, seed=seed)
        self.target = _MultimodalLSTMNet(hidden_dim=hidden_dim, seed=seed)
        self.target.copy_from(self.online)
        self.rng = np.random.default_rng(seed)
        self.episodes: List[MMEpisodeRecord] = []
        self.priorities: List[float] = []
        self.h = np.zeros(hidden_dim, dtype=np.float64)
        self.c = np.zeros(hidden_dim, dtype=np.float64)
        self.train_steps = 0
        # Adam optimizer moments (essential for multimodal LSTM scale conditioning)
        self._adam_keys = ("W_node", "W_edge", "W_lstm", "b_lstm", "W_val", "b_val", "W_adv", "b_adv")
        self._adam_m = {k: np.zeros_like(getattr(self.online, k)) for k in self._adam_keys}
        self._adam_v = {k: np.zeros_like(getattr(self.online, k)) for k in self._adam_keys}

    def reset_episode(self) -> None:
        self.h = np.zeros(self.hidden_dim, dtype=np.float64)
        self.c = np.zeros(self.hidden_dim, dtype=np.float64)

    def sync_target(self) -> None:
        self.target.copy_from(self.online)

    def select_action(self, obs: MultimodalObservation, *, explore: bool = False) -> Tuple[int, str, np.ndarray]:
        q, self.h, self.c, _ = self.online.step(
            obs.node_features, obs.edge_features, obs.syndrome_features, obs.global_features, self.h, self.c
        )
        if explore and self.rng.random() < self.epsilon:
            aid = int(self.rng.integers(0, N_MM_ACTIONS))
        else:
            aid = int(np.argmax(q))
        return aid, MULTIMODAL_ACTIONS[aid], q.copy()

    def store_episode(self, ep: MMEpisodeRecord) -> None:
        self.episodes.append(ep)
        self.priorities.append(max(self.priorities) if self.priorities else 1.0)

    def train_step(self, *, batch_size: int = 4, burn_in: int = 1, seed: int = 0) -> Dict[str, float]:
        if not self.episodes:
            return {"loss": 0.0, "grad_norm": 0.0}
        rng = np.random.default_rng(seed)
        prios = np.asarray(self.priorities, dtype=np.float64) ** 0.6
        probs = prios / np.sum(prios)
        k = min(int(batch_size), len(self.episodes))
        chosen = rng.choice(len(self.episodes), size=k, replace=False, p=probs)
        is_w = (len(self.episodes) * probs[chosen]) ** (-0.4)
        is_w /= max(float(is_w.max()), 1e-12)

        keys = ("W_node", "W_edge", "W_lstm", "b_lstm", "W_val", "b_val", "W_adv", "b_adv")
        acc = {nm: np.zeros_like(getattr(self.online, nm)) for nm in keys}
        losses: List[float] = []

        for rank, idx in enumerate(chosen):
            ep = self.episodes[int(idx)]
            T = len(ep.actions)
            h_on = np.zeros(self.hidden_dim, dtype=np.float64)
            c_on = np.zeros(self.hidden_dim, dtype=np.float64)
            h_tg = np.zeros(self.hidden_dim, dtype=np.float64)
            c_tg = np.zeros(self.hidden_dim, dtype=np.float64)
            q_on_list, q_tg_list, caches = [], [], []
            for t in range(T):
                q_o, h_on, c_on, ca = self.online.step(ep.node_seq[t], ep.edge_seq[t], ep.syn_seq[t], ep.glob_seq[t], h_on, c_on)
                q_t, h_tg, c_tg, _ = self.target.step(ep.node_seq[t], ep.edge_seq[t], ep.syn_seq[t], ep.glob_seq[t], h_tg, c_tg)
                q_on_list.append(q_o)
                q_tg_list.append(q_t)
                caches.append(ca)

            dh_carry = np.zeros(self.hidden_dim, dtype=np.float64)
            dc_carry = np.zeros(self.hidden_dim, dtype=np.float64)
            max_td = 0.0
            actual_burn = min(int(burn_in), max(0, T - 1))
            for t in reversed(range(T)):
                if t < actual_burn:
                    break
                act = int(ep.actions[t])
                rew = float(ep.rewards[t])
                if bool(ep.dones[t]) or (t + 1 >= T):
                    target = rew
                else:
                    a_star = int(np.argmax(q_on_list[t + 1]))
                    target = rew + self.gamma * float(q_tg_list[t + 1][a_star])
                td = float(q_on_list[t][act] - target)
                w = float(is_w[rank])
                losses.append(0.5 * w * td * td)
                max_td = max(max_td, abs(td))
                dq = np.zeros(N_MM_ACTIONS, dtype=np.float64)
                dq[act] = w * td
                dh_carry, dc_carry, gdict = self.online.backward_step(dq, dh_carry, dc_carry, caches[t])
                for nm in keys:
                    acc[nm] += gdict[nm]
            self.priorities[int(idx)] = max(max_td, 0.0) + 1e-3

        sc = 1.0 / max(k, 1)
        gnorm = float(np.sqrt(sum(float(np.sum((acc[nm] * sc) ** 2)) for nm in keys)))
        clip_sc = min(1.0, self.grad_clip / max(gnorm, 1e-12))

        self.train_steps += 1
        b1, b2, eps = 0.9, 0.999, 1.0e-8
        bc1 = 1.0 - b1 ** self.train_steps
        bc2 = 1.0 - b2 ** self.train_steps
        for nm in keys:
            g = clip_sc * (acc[nm] * sc)
            self._adam_m[nm] = b1 * self._adam_m[nm] + (1.0 - b1) * g
            self._adam_v[nm] = b2 * self._adam_v[nm] + (1.0 - b2) * (g * g)
            m_hat = self._adam_m[nm] / bc1
            v_hat = self._adam_v[nm] / bc2
            setattr(self.online, nm, getattr(self.online, nm) - self.lr * m_hat / (np.sqrt(v_hat) + eps))

        if self.train_steps % self.target_update_interval == 0:
            self.sync_target()

        return {"loss": float(np.mean(losses)) if losses else 0.0, "grad_norm": gnorm, "train_steps": float(self.train_steps)}

    def save_checkpoint(self, path: str | Path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "v4.3.0",
            "mode": self.mode,
            "hidden_dim": self.hidden_dim,
            "train_steps": self.train_steps,
            "online": {k: v.tolist() for k, v in self.online.state_dict().items()},
            "target": {k: v.tolist() for k, v in self.target.state_dict().items()},
        }
        raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        p.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def load_checkpoint(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema_version") != "v4.3.0":
            raise ValueError(f"Unsupported checkpoint schema_version: {data.get('schema_version')!r}")
        self.train_steps = int(data["train_steps"])
        self.online.load_state_dict(data["online"])
        self.target.load_state_dict(data["target"])
