#!/usr/bin/env python3
"""WP5 Track D — Same-Job Weight-Adaptation Ablation (MLP | LSTM | Transformer | GNN | R2D2+5-Stage | Layer 3).

Every candidate performs the EXACT SAME job in AVID's two-timescale architecture:
    Causal syndrome window history -> 9 continuous Q7.8 LLR weights -> FIXED Q7.8 Min-Sum BP + OSD-0

All learned models train strictly on the same multi-regime source distribution
(holding out pairs (1,2) [idx 1], (6,7) [idx 4], and alias_single_3 strictly unseen).
Evaluated on 12 disjoint test seeds x 16 epochs x 256 rounds = 49,152 rounds/regime
(245,760 total test rounds) across 5 regimes on identical per-round (s_x, err_z) streams.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from layer3.inference.labeled_fit import fit_rule_a
from training.algorithms.loss import compute_n_step_transformed_td_loss
from training.algorithms.target_network import TargetNetworkManager
from training.environments.decoder_in_loop import (
    CROSSTALK_PAIRS,
    EVENT_SIGS_X,
    STATIC_LUT_Z,
    count_logical_z_failures,
    decode_window_minsum_osd0_z,
    project_q78_weights_d3,
    sample_d3_circuit_window,
)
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
    build_operational_verifier_obs,
)

OUT_DIR = REPO_ROOT / "dataset" / "wp5_six_model_ablation" / "track_d_weight_adapters"
TEST_SEEDS = list(range(51000, 51012))  # 12 disjoint seeds -> 49,152 rounds/regime
NUM_EPOCHS = 16
WIN_ROUNDS = 256
SEQ_LEN = 4
GAMMA = 0.96
W_MIN, W_MAX = 16.0, 1536.0
W_SCALE = 1536.0

TRAIN_PAIR_IDXS = (0, 2, 3, 5, 6, 7, 8, 9, 10, 11)  # hold out (1,2)=idx 1 and (6,7)=idx 4!
TRAIN_SINGLE_QS = (0, 1, 2, 4, 5, 6, 7, 8)          # hold out q=3 (alias_flip_z3)!

REGIMES = (
    "in_dist_stationary",
    "unseen_pairs_12_67",
    "migrating_pair",
    "abrupt_burst_12_67",
    "alias_flip_z3",
)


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


def paired_bootstrap_ci(a: List[float], b: List[float], n_boot: int = 5000, seed: int = 20261226) -> Tuple[float, float, float]:
    diff_pp = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff_pp.size, size=(n_boot, diff_pp.size))
    boots = diff_pp[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(diff_pp.mean()), float(lo), float(hi)


def _base_theta(p_z: float = 0.008, p_zz: float = 0.002) -> np.ndarray:
    th = np.full(21, p_z, dtype=np.float64)
    th[9:] = p_zz
    return th


def _alias_match_rate(p_s: float, p_p: float, p_b: float) -> float:
    return float((p_s + p_p + p_b - 2 * p_s * p_p - 2 * p_s * p_b - 2 * p_p * p_b + 4 * p_s * p_p * p_b - p_b) / (1.0 - 2.0 * p_b))


def logical_z_bits(err_z: np.ndarray) -> np.ndarray:
    ez = err_z.astype(np.uint16)
    return (((ez >> 0) ^ (ez >> 3) ^ (ez >> 6)) & 1).astype(np.uint8)


def wilson_veto_mask(counts_sl: np.ndarray) -> int:
    z = 1.959963984540054
    z2 = z * z
    mask = 0
    for g in range(1, 16):
        n = int(counts_sl[g, 0] + counts_sl[g, 1])
        if n <= 0:
            continue
        sc = int(STATIC_LUT_Z[g])
        sl = ((sc >> 0) ^ (sc >> 3) ^ (sc >> 6)) & 1
        k = int(counts_sl[g, 1 - sl])
        p = k / n
        den = 1.0 + z2 / n
        ctr = (p + z2 / (2.0 * n)) / den
        half = z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / den
        if (ctr + half) < 0.5:
            mask |= 1 << g
    return mask


def apply_veto_to_weights(w_base: np.ndarray, w_proj: np.ndarray, veto_mask: int) -> np.ndarray:
    if veto_mask == 0:
        return w_proj
    w = w_proj.copy()
    for g in range(1, 16):
        if not ((veto_mask >> g) & 1):
            continue
        for k, (u, v) in enumerate(CROSSTALK_PAIRS):
            if int(EVENT_SIGS_X[9 + k]) == g:
                w[u] = w_base[u]
                w[v] = w_base[v]
        for q in range(9):
            if int(EVENT_SIGS_X[q]) == g:
                w[q] = w_base[q]
    return w


def test_theta_schedule(regime: str) -> List[np.ndarray]:
    st = _base_theta(0.008, 0.002)
    if regime == "in_dist_stationary":
        return [st.copy() for _ in range(NUM_EPOCHS)]
    if regime == "unseen_pairs_12_67":
        th = st.copy()
        th[1] = 0.042; th[2] = 0.042; th[6] = 0.045; th[7] = 0.045
        th[9 + 1] = 0.078; th[9 + 4] = 0.082
        return [th.copy() for _ in range(NUM_EPOCHS)]
    if regime == "migrating_pair":
        seq = []
        for pidx in (3, 2, 1, 4):
            th = st.copy()
            i, j = CROSSTALK_PAIRS[pidx]
            th[i] = 0.052; th[j] = 0.052; th[9 + pidx] = 0.080
            seq.extend([th] * 4)
        return seq
    if regime == "abrupt_burst_12_67":
        burst = st.copy()
        burst[1] = 0.042; burst[2] = 0.042; burst[6] = 0.045; burst[7] = 0.045
        burst[9 + 1] = 0.078; burst[9 + 4] = 0.082
        return [st.copy()] * 4 + [burst] * 8 + [st.copy()] * 4
    if regime == "alias_flip_z3":
        th = st.copy()
        th[4] = 0.055
        th[3] = _alias_match_rate(0.008, 0.075, 0.002)
        return [th.copy() for _ in range(NUM_EPOCHS)]
    raise ValueError(regime)


def _hist16(sx: np.ndarray) -> np.ndarray:
    return np.bincount(sx.astype(np.int64), minlength=16).astype(np.float64) / max(1, len(sx))


def _check_marginals_from_hist(h16: np.ndarray) -> np.ndarray:
    """4 X-stabilizer marginal flip rates from 16-bin histogram."""
    out = np.zeros(4, dtype=np.float64)
    for g in range(16):
        for c in range(4):
            if (g >> c) & 1:
                out[c] += h16[g]
    return out


def _build_hx_incidence() -> np.ndarray:
    H = np.zeros((4, 9), dtype=np.float64)
    for q in range(9):
        sig = int(EVENT_SIGS_X[q])
        for c in range(4):
            if (sig >> c) & 1:
                H[c, q] = 1.0
    return H


# ---------------------------------------------------------------------------
# Math helpers & Adam
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x * x * x)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x * x * x)
    t = np.tanh(u)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x)


class Adam:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 0.01) -> None:
        self.lr = lr; self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        b1c = 1.0 - 0.9 ** self.t
        b2c = 1.0 - 0.999 ** self.t
        for k in params:
            g = np.clip(grads[k], -5.0, 5.0)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            params[k] -= self.lr * (self.m[k] / b1c) / (np.sqrt(self.v[k] / b2c) + 1e-8)


def _clip_q78(w_norm: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(w_norm * W_SCALE), W_MIN, W_MAX).astype(np.int32)


# ---------------------------------------------------------------------------
# Multi-regime shared training data (strictly disjoint from unseen test shifts)
# ---------------------------------------------------------------------------
def build_multi_regime_train_episodes(n_eps: int = 80, seed: int = 88000) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    tx = _base_theta(0.005, 0.001)
    eps = []
    for ei in range(n_eps):
        kind = ei % 4
        if kind == 0:  # stationary
            seq = [_base_theta(0.008, 0.002) for _ in range(NUM_EPOCHS)]
            reg = "gaussian_stationary"
        elif kind == 1:  # in-dist pair crosstalk
            pidx = int(rng.choice(TRAIN_PAIR_IDXS))
            th = _base_theta(0.008, 0.002)
            i, j = CROSSTALK_PAIRS[pidx]
            th[i] = float(rng.uniform(0.035, 0.065))
            th[j] = float(rng.uniform(0.035, 0.065))
            th[9 + pidx] = float(rng.uniform(0.055, 0.095))
            seq = [th.copy() for _ in range(NUM_EPOCHS)]
            reg = "zz_crosstalk"
        elif kind == 2:  # burst (in-dist pair)
            pidx = int(rng.choice(TRAIN_PAIR_IDXS))
            st = _base_theta(0.008, 0.002)
            bt = st.copy()
            i, j = CROSSTALK_PAIRS[pidx]
            bt[i] = 0.050; bt[j] = 0.050; bt[9 + pidx] = 0.082
            seq = [st.copy()] * 4 + [bt] * 8 + [st.copy()] * 4
            reg = "nonstationary_burst"
        else:  # drift / migrating between in-dist pairs
            p1, p2 = rng.choice(TRAIN_PAIR_IDXS, size=2, replace=False)
            seq = []
            for k in range(NUM_EPOCHS):
                pidx = int(p1 if k < 8 else p2)
                th = _base_theta(0.008, 0.002)
                i, j = CROSSTALK_PAIRS[pidx]
                th[i] = 0.048; th[j] = 0.048; th[9 + pidx] = 0.075
                seq.append(th)
            reg = "ou_drift"

        h_seq = np.zeros((NUM_EPOCHS, 16), dtype=np.float64)
        w_tgt = np.zeros((NUM_EPOCHS, 9), dtype=np.float64)
        wins = []
        for k in range(NUM_EPOCHS):
            w = sample_d3_circuit_window(rng, seq[k], tx, window_rounds=WIN_ROUNDS)
            wins.append(w)
            h_seq[k] = _hist16(w["sx"])
            # Ground-truth target weights (used strictly inside TRAIN split for supervised adapters!)
            w_q78 = project_q78_weights_d3(seq[k][:9], seq[k][9:], pair_weight_scale=1.0, fallback=False)
            w_tgt[k] = w_q78.astype(np.float64) / W_SCALE
        eps.append({"regime": reg, "theta_seq": seq, "h_seq": h_seq, "w_tgt": w_tgt, "wins": wins})
    return eps


def _prepare_seq_dataset(eps: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Returns X_seq (M, SEQ_LEN, 16) causal window histograms and Y (M, 9) target Q7.8/1536."""
    xs, ys = [], []
    for ep in eps:
        h = ep["h_seq"]
        pad = np.vstack([np.repeat(h[:1], SEQ_LEN - 1, axis=0), h])
        for k in range(NUM_EPOCHS):
            xs.append(pad[k : k + SEQ_LEN])
            ys.append(ep["w_tgt"][k])
    return np.stack(xs), np.stack(ys)


# ---------------------------------------------------------------------------
# 4 Supervised Weight Adapters (all output 9 continuous Q7.8 LLRs!)
# ---------------------------------------------------------------------------
def train_adapter_mlp(X_seq: np.ndarray, Y: np.ndarray, seed: int = 11):
    rng = np.random.default_rng(seed)
    X = np.concatenate([X_seq[:, -1], X_seq[:, -2]], axis=1)  # (M, 32)
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-4)
    Xn = (X - mu) / sd
    H = 48
    p = {
        "W1": rng.normal(0, np.sqrt(2 / 32), (32, H)), "b1": np.zeros(H),
        "W2": rng.normal(0, np.sqrt(2 / H), (H, H)), "b2": np.zeros(H),
        "W3": rng.normal(0, np.sqrt(1 / H), (H, 9)), "b3": Y.mean(0).copy(),
    }
    opt = Adam(p, lr=0.008)
    n = Xn.shape[0]
    for _ in range(300):
        idx = rng.integers(0, n, size=128)
        xb, yb = Xn[idx], Y[idx]
        z1 = xb @ p["W1"] + p["b1"]; h1 = _gelu(z1)
        z2 = h1 @ p["W2"] + p["b2"]; h2 = _gelu(z2)
        pred = h2 @ p["W3"] + p["b3"]
        dp = 2.0 * (pred - yb) / len(idx)
        g = {"W3": h2.T @ dp, "b3": dp.sum(0)}
        dz2 = (dp @ p["W3"].T) * _gelu_grad(z2)
        g["W2"] = h1.T @ dz2; g["b2"] = dz2.sum(0)
        dz1 = (dz2 @ p["W2"].T) * _gelu_grad(z1)
        g["W1"] = xb.T @ dz1; g["b1"] = dz1.sum(0)
        opt.step(p, g)

    def predict(h_seq: np.ndarray) -> np.ndarray:
        x = np.concatenate([h_seq[-1], h_seq[-2]])
        xn = (x - mu) / sd
        h1 = _gelu(xn @ p["W1"] + p["b1"])
        h2 = _gelu(h1 @ p["W2"] + p["b2"])
        return _clip_q78(h2 @ p["W3"] + p["b3"])
    return predict


def train_adapter_lstm(X_seq: np.ndarray, Y: np.ndarray, seed: int = 22):
    rng = np.random.default_rng(seed)
    mu, sd = X_seq.mean((0, 1)), np.maximum(X_seq.std((0, 1)), 1e-4)
    Xn = (X_seq - mu) / sd
    H = 32
    p = {
        "Wz": rng.normal(0, 0.2, (16 + H, H)), "bz": np.zeros(H),
        "Wr": rng.normal(0, 0.2, (16 + H, H)), "br": np.zeros(H),
        "Wh": rng.normal(0, 0.2, (16 + H, H)), "bh": np.zeros(H),
        "Wo": rng.normal(0, np.sqrt(1 / H), (H, 9)), "bo": Y.mean(0).copy(),
    }
    opt = Adam(p, lr=0.008)
    n = Xn.shape[0]
    for _ in range(300):
        idx = rng.integers(0, n, size=128)
        sb, yb = Xn[idx], Y[idx]
        h = np.zeros((len(idx), H))
        cache = []
        for t in range(SEQ_LEN):
            xh = np.concatenate([sb[:, t], h], axis=1)
            z = _sigmoid(xh @ p["Wz"] + p["bz"])
            r = _sigmoid(xh @ p["Wr"] + p["br"])
            ci = np.concatenate([sb[:, t], r * h], axis=1)
            c = np.tanh(ci @ p["Wh"] + p["bh"])
            hn = (1 - z) * h + z * c
            cache.append((h, xh, z, r, ci, c))
            h = hn
        pred = h @ p["Wo"] + p["bo"]
        dp = 2.0 * (pred - yb) / len(idx)
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Wo"] = h.T @ dp; g["bo"] = dp.sum(0)
        dh = dp @ p["Wo"].T
        for t in range(SEQ_LEN - 1, -1, -1):
            hp, xh, z, r, ci, c = cache[t]
            dc = dh * z * (1 - c * c)
            g["Wh"] += ci.T @ dc; g["bh"] += dc.sum(0)
            dci = dc @ p["Wh"].T
            dr = dci[:, 16:] * hp * r * (1 - r)
            g["Wr"] += xh.T @ dr; g["br"] += dr.sum(0)
            dz = dh * (c - hp) * z * (1 - z)
            g["Wz"] += xh.T @ dz; g["bz"] += dz.sum(0)
            dh = dh * (1 - z) + dci[:, 16:] * r + dz @ p["Wz"][16:].T + dr @ p["Wr"][16:].T
        opt.step(p, g)

    def predict(h_seq: np.ndarray) -> np.ndarray:
        sn = (h_seq - mu) / sd
        h = np.zeros(H)
        for t in range(SEQ_LEN):
            xh = np.concatenate([sn[t], h])
            z = _sigmoid(xh @ p["Wz"] + p["bz"])
            r = _sigmoid(xh @ p["Wr"] + p["br"])
            c = np.tanh(np.concatenate([sn[t], r * h]) @ p["Wh"] + p["bh"])
            h = (1 - z) * h + z * c
        return _clip_q78(h @ p["Wo"] + p["bo"])
    return predict


def train_adapter_transformer(X_seq: np.ndarray, Y: np.ndarray, seed: int = 33):
    rng = np.random.default_rng(seed)
    mu, sd = X_seq.mean((0, 1)), np.maximum(X_seq.std((0, 1)), 1e-4)
    Xn = (X_seq - mu) / sd
    D = 24
    p = {
        "We": rng.normal(0, 0.25, (16, D)), "pe": rng.normal(0, 0.08, (SEQ_LEN, D)),
        "Wq": rng.normal(0, 0.2, (D, D)), "Wk": rng.normal(0, 0.2, (D, D)), "Wv": rng.normal(0, 0.2, (D, D)),
        "Wo": rng.normal(0, np.sqrt(1 / D), (D, 9)), "bo": Y.mean(0).copy(),
    }
    opt = Adam(p, lr=0.008)
    n = Xn.shape[0]
    for _ in range(300):
        idx = rng.integers(0, n, size=128)
        sb, yb = Xn[idx], Y[idx]
        x = sb @ p["We"] + p["pe"][None, :, :]
        q = x[:, -1] @ p["Wq"]; k = x @ p["Wk"]; v = x @ p["Wv"]
        sc = np.einsum("bd,bld->bl", q, k) / np.sqrt(D)
        sc -= sc.max(axis=1, keepdims=True)
        att = np.exp(sc) / np.exp(sc).sum(axis=1, keepdims=True)
        rep = x[:, -1] + np.einsum("bl,bld->bd", att, v)
        pred = rep @ p["Wo"] + p["bo"]
        dp = 2.0 * (pred - yb) / len(idx)
        drep = dp @ p["Wo"].T
        dv = att[:, :, None] * drep[:, None, :]
        datt = np.einsum("bd,bld->bl", drep, v)
        ds = att * (datt - (att * datt).sum(axis=1, keepdims=True)) / np.sqrt(D)
        dq = np.einsum("bl,bld->bd", ds, k)
        dk = ds[:, :, None] * q[:, None, :]
        dx = dk @ p["Wk"].T + dv @ p["Wv"].T
        dx[:, -1] += drep + dq @ p["Wq"].T
        g = {
            "Wo": rep.T @ dp, "bo": dp.sum(0),
            "Wv": np.einsum("bld,blk->dk", x, dv),
            "Wk": np.einsum("bld,blk->dk", x, dk),
            "Wq": x[:, -1].T @ dq,
            "We": np.einsum("blf,bld->fd", sb, dx),
            "pe": dx.sum(0),
        }
        opt.step(p, g)

    def predict(h_seq: np.ndarray) -> np.ndarray:
        sn = (h_seq - mu) / sd
        x = sn @ p["We"] + p["pe"]
        q = x[-1] @ p["Wq"]; k = x @ p["Wk"]; v = x @ p["Wv"]
        sc = (k @ q) / np.sqrt(D); sc -= sc.max()
        att = np.exp(sc) / np.exp(sc).sum()
        rep = x[-1] + att @ v
        return _clip_q78(rep @ p["Wo"] + p["bo"])
    return predict


def train_adapter_gnn(X_seq: np.ndarray, Y: np.ndarray, seed: int = 44):
    """Topology-aware [[9,1,3]] bipartite GNN: check node features (hist-projected) <-> 9 qubit nodes -> 9 Q7.8 LLRs."""
    rng = np.random.default_rng(seed)
    Hx = _build_hx_incidence()  # (4, 9)
    # Build per-qubit local syndrome features from exact check-signature incidence:
    # For each qubit q: [sum of h16[g] matching check c in N(q) (mean, max), exact h16[sig(q)], total non-trivial]
    def _qubit_feats(h16_batch: np.ndarray) -> np.ndarray:
        # h16_batch: (B, 16) -> (B, 9, 6)
        B = h16_batch.shape[0]
        cm = np.stack([h16_batch[:, [g for g in range(16) if (g >> c) & 1]].sum(axis=1) for c in range(4)], axis=1)  # (B, 4)
        non_triv = (1.0 - h16_batch[:, 0])
        out = np.zeros((B, 9, 6), dtype=np.float64)
        for q in range(9):
            sig = int(EVENT_SIGS_X[q])
            cs = [c for c in range(4) if (sig >> c) & 1]
            cvals = cm[:, cs]
            out[:, q, 0] = cvals.mean(axis=1)
            out[:, q, 1] = cvals.min(axis=1)
            out[:, q, 2] = cvals.max(axis=1)
            out[:, q, 3] = h16_batch[:, sig]
            out[:, q, 4] = non_triv
            out[:, q, 5] = float(len(cs)) / 4.0
        return out

    # Shared per-qubit weights + check<->qubit message passing = true permutation/spatial equivariance!
    F_in, H = 6, 20
    Q_feats = _qubit_feats(X_seq[:, -1])  # (M, 9, 6)
    mu, sd = Q_feats.mean((0, 1)), np.maximum(Q_feats.std((0, 1)), 1e-4)
    Qn = (Q_feats - mu) / sd
    A_qc = Hx / np.maximum(Hx.sum(axis=1, keepdims=True), 1.0)  # (4, 9)
    A_cq = Hx / np.maximum(Hx.sum(axis=0, keepdims=True), 1.0)  # (4, 9)
    A_qq = A_cq.T @ A_qc  # (9, 9) normalized 2-hop qubit-qubit coupling through shared checks

    p = {
        "W1": rng.normal(0, np.sqrt(2 / F_in), (F_in, H)), "b1": np.zeros(H),
        "Wmp": rng.normal(0, np.sqrt(1 / H), (H, H)),
        "W2": rng.normal(0, np.sqrt(2 / H), (H, H)), "b2": np.zeros(H),
        "Wo": rng.normal(0, np.sqrt(1 / H), (H,)), "bo": np.array([float(Y.mean())]),
    }
    opt = Adam(p, lr=0.01)
    n = Qn.shape[0]
    for _ in range(300):
        idx = rng.integers(0, n, size=128)
        qb, yb = Qn[idx], Y[idx]  # (B, 9, 6), (B, 9)
        z1 = qb @ p["W1"] + p["b1"]; h1 = _gelu(z1)
        mp = np.einsum("ij,bjh->bih", A_qq, h1) @ p["Wmp"]
        z2 = h1 + mp; h2 = _gelu(z2 @ p["W2"] + p["b2"])
        pred = h2 @ p["Wo"] + p["bo"][0]  # (B, 9)
        dp = 2.0 * (pred - yb) / len(idx)  # (B, 9)
        g = {"Wo": np.einsum("bqh,bq->h", h2, dp), "bo": np.array([dp.sum()])}
        dh2 = dp[:, :, None] * p["Wo"][None, None, :]
        dz2lin = dh2 * _gelu_grad(z2 @ p["W2"] + p["b2"])
        g["W2"] = np.einsum("bqh,bqk->hk", z2, dz2lin)
        g["b2"] = dz2lin.sum((0, 1))
        dz2 = dz2lin @ p["W2"].T
        g["Wmp"] = np.einsum("bih,bik->hk", np.einsum("ij,bjh->bih", A_qq, h1), dz2)
        dh1 = dz2 + np.einsum("ji,bjh->bih", A_qq, dz2 @ p["Wmp"].T)
        dz1 = dh1 * _gelu_grad(z1)
        g["W1"] = np.einsum("bqf,bqh->fh", qb, dz1)
        g["b1"] = dz1.sum((0, 1))
        opt.step(p, g)

    def predict(h_seq: np.ndarray) -> np.ndarray:
        qf = (_qubit_feats(h_seq[-1:]) - mu) / sd
        h1 = _gelu(qf @ p["W1"] + p["b1"])
        mp = np.einsum("ij,bjh->bih", A_qq, h1) @ p["Wmp"]
        h2 = _gelu((h1 + mp) @ p["W2"] + p["b2"])
        pred = (h2 @ p["Wo"] + p["bo"][0])[0]
        return _clip_q78(pred)
    return predict


# ---------------------------------------------------------------------------
# Pure-RL Multi-Regime R2D2 + 5-Stage Verifier Reward (same job: Q7.8 weights!)
# ---------------------------------------------------------------------------
def _op_risk(post: Dict[str, Any], action_id: int) -> Tuple[float, float]:
    pm = np.asarray(post["posterior_mean_21"], dtype=np.float64)
    pv = np.asarray(post["posterior_var_21"], dtype=np.float64)
    hx = np.asarray(post["hist_x_16"], dtype=np.float64)
    pair_s = float(ACTION_DEFINITIONS[action_id]["pair_weight_scale"])
    mismatch = abs(pair_s - float(np.clip(np.max(pm[9:21]) / 0.04, 0.0, 1.3)))
    return float(np.clip(0.35 * (1.0 - float(hx[0])) + 0.08 * mismatch, 0.0, 1.0)), float(np.clip(1.0 / (1.0 + 200.0 * float(np.mean(pv))), 0.05, 0.99))


def train_multi_regime_r2d2_5stage(train_eps: List[Dict[str, Any]], seeds: Tuple[int, ...] = (2026, 2027, 2028)) -> List[R2D2Network]:
    rng = np.random.default_rng(71717)
    tx = _base_theta(0.005, 0.001)
    rl_eps = []
    for ei, tep in enumerate(train_eps[:48]):
        adapter = _StandaloneSyndromeLaplaceAdapter(temporal_beta=0.55)
        ob = ObservationBuilder(max_config_age_epochs=16)
        resp = resolve_regime_responsibilities(regime=tep["regime"])
        rvec = np.array([resp[r] for r in CANONICAL_REGIMES], dtype=np.float64)
        wins = tep["wins"]
        p0 = adapter.step_from_syndrome_windows(wins[0]["sx"], wins[0]["sz"], recalibrate=False)
        obs = ob.build_from_posterior_and_syndromes(p0, syndromes_x=wins[0]["sx"], syndromes_z=wins[0]["sz"])["observation_82"].astype(np.float64)
        obs_l, act_l, rd_l, dn_l, vobs_l, rp_l, al_l = [], [], [], [], [], [], []
        rp0, cf0 = _op_risk(p0, 0)
        vobs_l.append(build_operational_verifier_obs(
            risk_before=rp0, risk_after=rp0, risk_confidence=cf0, switch_rate=0.0,
            missed_adaptation=0.0, commit_valid=1.0, cal_time_us=0.0, infer_time_us=30.0,
            commit_time_us=0.0, regime_vec=rvec,
        ))
        rp_l.append(rp0); prev_a = 0
        for k in range(NUM_EPOCHS):
            act = int(rng.integers(0, 6)) if rng.random() < 0.55 else (0 if tep["regime"] == "gaussian_stationary" else 2)
            sp = ACTION_DEFINITIONS[act]
            adapter.configure_from_action(float(sp["temporal_beta"]), recalibrate=bool(sp["recalibrate"]))
            pa = adapter.step_from_syndrome_windows(wins[k]["sx"], wins[k]["sz"], recalibrate=bool(sp["recalibrate"]))
            pm = np.asarray(pa["posterior_mean_21"], dtype=np.float64)
            wq = project_q78_weights_d3(pm[:9], pm[9:], float(sp["pair_weight_scale"]), fallback=bool(sp["fallback"]))
            corr = decode_window_minsum_osd0_z(wins[k]["sx"], w_q78=wq, bp_iterations=int(sp["bp_iterations"]))
            na = count_logical_z_failures(wins[k]["err_z"], corr)
            ns = count_logical_z_failures(wins[k]["err_z"], STATIC_LUT_Z[wins[k]["sx"]])
            rd = float(compute_noise_aware_reward(
                action_id=act, qubit_gains=np.zeros(9), ler_action=na / WIN_ROUNDS, ler_reference=ns / WIN_ROUNDS,
                regime=tep["regime"], prev_action_id=prev_a, in_burst=(tep["regime"] != "gaussian_stationary"),
            )["reward/total_reward"])
            obs_l.append(obs.copy()); act_l.append(act); rd_l.append(rd); dn_l.append(1.0 if k == NUM_EPOCHS - 1 else 0.0)
            al_l.append(bool(float(sp["pair_weight_scale"]) >= 1.15 and float(np.max(pm[9:21])) < 0.022 and not sp["fallback"]))
            sw = 1.0 if act != prev_a else 0.0
            ob.record_action_update(config_changed=(act != prev_a))
            if k < NUM_EPOCHS - 1:
                pn = adapter.step_from_syndrome_windows(wins[k + 1]["sx"], wins[k + 1]["sz"], recalibrate=False)
                obs = ob.build_from_posterior_and_syndromes(pn, syndromes_x=wins[k + 1]["sx"], syndromes_z=wins[k + 1]["sz"])["observation_82"].astype(np.float64)
                rpn, cfn = _op_risk(pn, act)
            else:
                rpn, cfn = _op_risk(pa, act)
            vobs_l.append(build_operational_verifier_obs(
                risk_before=rp_l[-1], risk_after=rpn, risk_confidence=cfn, switch_rate=sw,
                missed_adaptation=0.0, commit_valid=1.0,
                cal_time_us=250.0 if sp["recalibrate"] else 0.0,
                infer_time_us=22.0 * int(sp["bp_iterations"]),
                commit_time_us=45.0 if sw > 0 else 0.0,
                regime_vec=rvec,
            ))
            rp_l.append(rpn); prev_a = act
        rl_eps.append({"obs": np.stack(obs_l), "actions": np.asarray(act_l, np.int64), "rd": np.asarray(rd_l), "dones": np.asarray(dn_l), "vobs": vobs_l, "rp": rp_l, "al": al_l, "reg": tep["regime"]})

    proc = FiveStageVerifierRewardProcessor(hidden_dim=32, num_graph_blocks=2, gamma=GAMMA, phi_max=0.50, lambda_s=0.25, lambda_p=0.40, seed=2026)
    tgts = []
    for ep in rl_eps:
        run = 0.0; arr = [0.0] * NUM_EPOCHS
        for t in range(NUM_EPOCHS - 1, -1, -1):
            run = (ep["rp"][t] - ep["rp"][t + 1]) + GAMMA * run
            arr[t] = float(np.clip(run, -0.45, 0.45))
        tgts.append(arr)
    proc.fit_and_freeze_potential([e["vobs"][:-1] for e in rl_eps], tgts, l2=2.0)

    r3_eps = []
    for ep in rl_eps:
        mem = proc.stage4.init_state(1)
        out = np.zeros_like(ep["rd"])
        for t in range(NUM_EPOCHS):
            res, mem = proc.step_reward(r_dense=float(ep["rd"][t]), obs_curr=ep["vobs"][t], obs_next=ep["vobs"][t + 1], mem_curr=mem, done=(ep["dones"][t] > 0.5), unvetoed_alias_flag=ep["al"][t])
            out[t] = res["r_total"]
        r3_eps.append(out)

    nets = []
    for sd in seeds:
        net = R2D2Network(input_dim=82, hidden_dim=64, num_actions=6, num_qubits=9, seed=sd)
        tm = TargetNetworkManager(online_net=net, sync_interval=25, tau=1.0)
        rep = PrioritizedSequenceReplayBuffer(capacity=2048, alpha=0.6, eta=0.9, seed=sd)
        for ep, rw in zip(rl_eps, r3_eps):
            segs = slice_episode_into_segments(
                obs=ep["obs"], actions=ep["actions"], rewards=rw, dones=ep["dones"],
                target_gains=np.zeros((NUM_EPOCHS, 9)), optimal_actions=np.zeros(NUM_EPOCHS, np.int64),
                h_states=np.zeros((NUM_EPOCHS, 64)), c_states=np.zeros((NUM_EPOCHS, 64)),
                burn_in_steps=4, unroll_steps=4, n_step_td=3, stride=2,
                family=ep["reg"], seed=sd, trajectory_id=f"d_{sd}",
            )
            for s in segs:
                rep.add(s)
        am = {k: np.zeros_like(v) for k, v in net.parameters().items()}
        av = {k: np.zeros_like(v) for k, v in net.parameters().items()}
        for st in range(1, 121):
            batch, idxs, iw = rep.sample(16, beta=min(1.0, 0.4 + 0.6 * st / 120))
            acc = {k: np.zeros_like(v) for k, v in net.parameters().items()}
            tds = []
            for seg, w in zip(batch, iw):
                _, td, gr = compute_n_step_transformed_td_loss(
                    online_net=net, target_net=tm.target_net, segment=seg,
                    burn_in_steps=4, unroll_steps=4, n_step_td=3, gamma=GAMMA,
                    is_weight=float(w), gain_loss_weight=0.0, action_margin_weight=0.0,
                )
                tds.append(td)
                for k in acc:
                    acc[k] += gr[k] / len(batch)
            rep.update_priorities(idxs, tds)
            gn = float(np.sqrt(max(sum(float(np.sum(g * g)) for g in acc.values()), 0.0)))
            cs = min(1.0, 5.0 / (gn + 1e-12))
            for k, par in net.parameters().items():
                g = acc[k] * cs
                am[k] = 0.9 * am[k] + 0.1 * g
                av[k] = 0.999 * av[k] + 0.001 * g * g
                par -= 0.0022 * (am[k] / (1 - 0.9 ** st)) / (np.sqrt(av[k] / (1 - 0.999 ** st)) + 1e-8)
            tm.step()
        nets.append(net)
    return nets


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[track-d] Building multi-regime training episodes (80 x 16 x 256 = 327,680 rounds)...")
    train_eps = build_multi_regime_train_episodes(n_eps=80)
    X_seq, Y = _prepare_seq_dataset(train_eps)

    print("[track-d] Training 4 supervised weight adapters (MLP, LSTM, Transformer, GNN) on identical target Q7.8...")
    sup_adapters = {
        "adapter_mlp": train_adapter_mlp(X_seq, Y),
        "adapter_lstm": train_adapter_lstm(X_seq, Y),
        "adapter_transformer": train_adapter_transformer(X_seq, Y),
        "adapter_gnn": train_adapter_gnn(X_seq, Y),
    }

    print("[track-d] Training multi-regime pure-RL R2D2 + 5-stage verifier reward (3 seeds)...")
    r2d2_nets = train_multi_regime_r2d2_5stage(train_eps)
    frozen_v2, _ = load_r2d2_checkpoint_bin(REPO_ROOT / "checkpoints" / "v2" / "r2d2_v2_trained.bin", expected_version=2)

    all_models = [
        "oracle_true_theta_q78",
        "static_q78",
        "adapter_mlp",
        "adapter_lstm",
        "adapter_transformer",
        "adapter_gnn",
        "layer3_fit_proj",
        "r2d2_v2_frozen_82d",
        "r2d2_arm3_5stage",
        "layer3_fit_proj+hybrid_ab256",
        "r2d2_arm3+hybrid_ab256",
    ]
    ler_matrix: Dict[str, Dict[str, List[float]]] = {m: {rg: [] for rg in REGIMES} for m in all_models}
    rmse_matrix: Dict[str, Dict[str, List[float]]] = {m: {rg: [] for rg in REGIMES} for m in all_models}
    tx = _base_theta(0.005, 0.001)
    zeros_sl = np.zeros((16, 2), dtype=np.float64)

    for rg in REGIMES:
        print(f"[track-d] Evaluating regime '{rg}' (12 disjoint seeds x 4,096 rounds)...")
        th_seq = test_theta_schedule(rg)
        oracle_ws = [project_q78_weights_d3(th[:9], th[9:], pair_weight_scale=1.0, fallback=False).astype(np.int32) for th in th_seq]
        static_w = project_q78_weights_d3(_base_theta()[:9], _base_theta()[9:], pair_weight_scale=0.0, fallback=True).astype(np.int32)

        for sd in TEST_SEEDS:
            e_rng = np.random.default_rng(sd + 999)
            wins = [sample_d3_circuit_window(e_rng, th_seq[k], tx, window_rounds=WIN_ROUNDS) for k in range(NUM_EPOCHS)]
            h_raw = np.stack([_hist16(w["sx"]) for w in wins])
            h_pad = np.vstack([np.repeat(h_raw[:1], SEQ_LEN - 1, axis=0), h_raw])

            # Round-0 labeled N=256 calibration (ONLY used by +hybrid_ab256!)
            c_rng = np.random.default_rng(100_000_000 + sd)
            cw = sample_d3_circuit_window(c_rng, th_seq[0], tx, window_rounds=256)
            c_sl = np.zeros((16, 2), dtype=np.int64)
            for sv, lv in zip(cw["sx"], logical_z_bits(cw["err_z"])):
                c_sl[int(sv), int(lv)] += 1
            vm = wilson_veto_mask(c_sl)

            # Precompute Layer-3 unlabeled & hybrid-256 MAP theta fits per epoch (exact EMA + jump reset)
            ema_h = np.zeros(16)
            th_u, th_h = [], []
            for k in range(NUM_EPOCHS):
                hc = np.bincount(wins[k]["sx"].astype(np.int64), minlength=16).astype(np.float64)
                ema_h = hc if k == 0 else (0.55 * ema_h + 0.45 * hc)
                if k > 0:
                    prev_nt = 1.0 - float(np.bincount(wins[k - 1]["sx"].astype(np.int64), minlength=16)[0]) / WIN_ROUNDS
                    cur_nt = 1.0 - float(hc[0]) / WIN_ROUNDS
                    if abs(cur_nt - prev_nt) >= 0.06:
                        ema_h = hc
                th_u.append(fit_rule_a(zeros_sl, ema_h, lam=0.05, max_iter=30, with_laplace=False)["theta"])
                th_h.append(fit_rule_a(c_sl, ema_h, lam=0.05, max_iter=30, with_laplace=False)["theta"])

            def _score_fixed_seq(mname: str, w_list: List[np.ndarray], k_list: List[int]) -> None:
                fails = 0; sq = 0.0
                for k in range(NUM_EPOCHS):
                    corr = decode_window_minsum_osd0_z(wins[k]["sx"], w_q78=w_list[k], bp_iterations=k_list[k])
                    fails += int(count_logical_z_failures(wins[k]["err_z"], corr))
                    sq += float(np.mean((w_list[k].astype(np.float64) - oracle_ws[k].astype(np.float64)) ** 2))
                ler_matrix[mname][rg].append(fails / (NUM_EPOCHS * WIN_ROUNDS))
                rmse_matrix[mname][rg].append(float(np.sqrt(sq / NUM_EPOCHS)))

            _score_fixed_seq("oracle_true_theta_q78", oracle_ws, [4] * NUM_EPOCHS)
            _score_fixed_seq("static_q78", [static_w] * NUM_EPOCHS, [3] * NUM_EPOCHS)

            for mname, fn in sup_adapters.items():
                ws = [fn(h_pad[k : k + SEQ_LEN]) for k in range(NUM_EPOCHS)]
                _score_fixed_seq(mname, ws, [4] * NUM_EPOCHS)

            ws_l3 = [project_q78_weights_d3(th_u[k][:9], th_u[k][9:], pair_weight_scale=1.0).astype(np.int32) for k in range(NUM_EPOCHS)]
            _score_fixed_seq("layer3_fit_proj", ws_l3, [4] * NUM_EPOCHS)

            ws_l3h = []
            for k in range(NUM_EPOCHS):
                wb = project_q78_weights_d3(th_h[k][:9], th_h[k][9:], pair_weight_scale=0.0)
                wp = project_q78_weights_d3(th_h[k][:9], th_h[k][9:], pair_weight_scale=1.0)
                ws_l3h.append(apply_veto_to_weights(wb, wp, vm).astype(np.int32))
            _score_fixed_seq("layer3_fit_proj+hybrid_ab256", ws_l3h, [4] * NUM_EPOCHS)

            def _score_r2d2(mname: str, nets: List[R2D2Network], use_hybrid: bool = False, use_gains: bool = False) -> None:
                fl_s, rm_s = [], []
                for net in nets:
                    adapter = _StandaloneSyndromeLaplaceAdapter(temporal_beta=0.55)
                    ob = ObservationBuilder(max_config_age_epochs=16)
                    h = np.zeros(64); c = np.zeros(64); prev_a = 0
                    fails = 0; sq = 0.0
                    for k in range(NUM_EPOCHS):
                        post = adapter.step_from_syndrome_windows(wins[k]["sx"], wins[k]["sz"], recalibrate=False)
                        obs = ob.build_from_posterior_and_syndromes(post, syndromes_x=wins[k]["sx"], syndromes_z=wins[k]["sz"])["observation_82"].astype(np.float64)
                        out = net.step(obs, h, c)
                        act = int(out["action_id"])
                        h, c = out["h_next"], out["c_next"]
                        sp = ACTION_DEFINITIONS[act]
                        ps, kp = float(sp["pair_weight_scale"]), int(sp["bp_iterations"])
                        gains = np.clip(1.0 + np.asarray(out["qubit_gains"], dtype=np.float64), 0.72, 1.28) if (use_gains and ps > 0) else None
                        th_e = th_h[k] if use_hybrid else th_u[k]
                        wb = project_q78_weights_d3(th_e[:9], th_e[9:], pair_weight_scale=0.0)
                        wp = project_q78_weights_d3(th_e[:9], th_e[9:], pair_weight_scale=ps, qubit_gains=gains, fallback=(act == 5))
                        wu = (apply_veto_to_weights(wb, wp, vm) if use_hybrid else wp).astype(np.int32)
                        corr = decode_window_minsum_osd0_z(wins[k]["sx"], w_q78=wu, bp_iterations=kp)
                        fails += int(count_logical_z_failures(wins[k]["err_z"], corr))
                        sq += float(np.mean((wu.astype(np.float64) - oracle_ws[k].astype(np.float64)) ** 2))
                        ob.record_action_update(config_changed=(act != prev_a))
                        prev_a = act
                    fl_s.append(fails / (NUM_EPOCHS * WIN_ROUNDS))
                    rm_s.append(float(np.sqrt(sq / NUM_EPOCHS)))
                ler_matrix[mname][rg].append(float(np.mean(fl_s)))
                rmse_matrix[mname][rg].append(float(np.mean(rm_s)))

            _score_r2d2("r2d2_v2_frozen_82d", [frozen_v2], use_hybrid=False, use_gains=True)
            _score_r2d2("r2d2_arm3_5stage", r2d2_nets, use_hybrid=False, use_gains=False)
            _score_r2d2("r2d2_arm3+hybrid_ab256", r2d2_nets, use_hybrid=True, use_gains=False)

    # Assemble summary rows
    non_alias = ("in_dist_stationary", "unseen_pairs_12_67", "migrating_pair", "abrupt_burst_12_67")
    rows = []
    for m in all_models:
        row: Dict[str, Any] = {"model": m}
        for rg in REGIMES:
            row[f"{rg}_ler_pct"] = round(100.0 * float(np.mean(ler_matrix[m][rg])), 3)
            row[f"{rg}_rmse"] = round(float(np.mean(rmse_matrix[m][rg])), 1)
        row["mean_4_nonalias_ler_pct"] = round(float(np.mean([row[f"{rg}_ler_pct"] for rg in non_alias])), 3)
        row["mean_all5_ler_pct"] = round(float(np.mean([row[f"{rg}_ler_pct"] for rg in REGIMES])), 3)
        row["mean_4_nonalias_rmse"] = round(float(np.mean([row[f"{rg}_rmse"] for rg in non_alias])), 1)
        rows.append(row)

    # Paired stats: r2d2_arm3_5stage vs every adapter on unseen_pairs_12_67 & migrating_pair & abrupt_burst_12_67
    stats_pairs = []
    for rg in ("in_dist_stationary", "unseen_pairs_12_67", "migrating_pair", "abrupt_burst_12_67", "alias_flip_z3"):
        for other in ("adapter_mlp", "adapter_lstm", "adapter_transformer", "adapter_gnn", "layer3_fit_proj"):
            d, lo, hi = paired_bootstrap_ci(ler_matrix["r2d2_arm3_5stage"][rg], ler_matrix[other][rg])
            stats_pairs.append({
                "regime": rg,
                "comparison": f"r2d2_arm3_5stage - {other}",
                "diff_pp": round(d, 3),
                "ci95_lo_pp": round(lo, 3),
                "ci95_hi_pp": round(hi, 3),
                "wilcoxon_p": round(safe_wilcoxon(ler_matrix["r2d2_arm3_5stage"][rg], ler_matrix[other][rg]), 6),
            })

    csv_p = OUT_DIR / "track_d_scoreboard.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    summary = {
        "schema_version": "avid-wp5-track-d-weight-adapters-v1",
        "n_test_seeds": len(TEST_SEEDS),
        "rounds_per_regime": len(TEST_SEEDS) * NUM_EPOCHS * WIN_ROUNDS,
        "total_test_rounds": len(REGIMES) * len(TEST_SEEDS) * NUM_EPOCHS * WIN_ROUNDS,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "rows": rows,
        "paired_comparisons": stats_pairs,
    }
    json_p = OUT_DIR / "track_d_summary.json"
    json_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# WP5 Track D — Same-Job Weight-Adaptation Ablation Scoreboard",
        "",
        f"- **Protocol:** [WP5_TRACK_D_PROTOCOL.md](WP5_TRACK_D_PROTOCOL.md)",
        f"- **Shared Job:** `syndrome window history → 9 continuous Q7.8 LLR weights → FIXED Q7.8 Min-Sum BP + OSD-0`",
        f"- **Shared Streams:** `{len(TEST_SEEDS)}` disjoint seeds (`{TEST_SEEDS[0]}..{TEST_SEEDS[-1]}`) × `{NUM_EPOCHS}` epochs × `{WIN_ROUNDS}` rounds = **`{summary['rounds_per_regime']:,}` rounds/regime** (**`{summary['total_test_rounds']:,}` total test rounds**)",
        f"- **Runtime:** `{summary['elapsed_seconds']:.1f}s` | **Boundary:** Simulation only (`d=3` code-capacity noise, pure-NumPy implementations).",
        "",
        "## 1. End-to-End Z-LER (%) — Identical `Q7.8 BP + OSD-0` Hardware Decoder",
        "",
        "| Weight Adapter | `stationary` | `unseen_pairs` | `migrating_pair` | `abrupt_burst` | Mean (4 Non-Alias) | `alias_flip_z3` | Mean (All 5) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r['model']}` | {r['in_dist_stationary_ler_pct']:.3f}% | {r['unseen_pairs_12_67_ler_pct']:.3f}% | "
            f"{r['migrating_pair_ler_pct']:.3f}% | {r['abrupt_burst_12_67_ler_pct']:.3f}% | "
            f"**{r['mean_4_nonalias_ler_pct']:.3f}%** | {r['alias_flip_z3_ler_pct']:.3f}% | {r['mean_all5_ler_pct']:.3f}% |"
        )
    md.extend([
        "",
        "## 2. Direct Weight-Adaptation Accuracy — Q7.8 LLR RMSE vs `oracle_true_theta_q78` *(Lower = Better)*",
        "",
        "| Weight Adapter | `stationary` | `unseen_pairs` | `migrating_pair` | `abrupt_burst` | Mean (4 Non-Alias) | `alias_flip_z3` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in rows:
        md.append(
            f"| `{r['model']}` | {r['in_dist_stationary_rmse']:.1f} | {r['unseen_pairs_12_67_rmse']:.1f} | "
            f"{r['migrating_pair_rmse']:.1f} | {r['abrupt_burst_12_67_rmse']:.1f} | "
            f"**{r['mean_4_nonalias_rmse']:.1f}** | {r['alias_flip_z3_rmse']:.1f} |"
        )
    md.extend([
        "",
        "## 3. Paired Bootstrap 95% CIs (`r2d2_arm3_5stage − adapter`, negative = R2D2 better)",
        "",
        "| Regime | Comparison | Δ (pp) | 95% CI (pp) | Wilcoxon `p` |",
        "| :--- | :--- | ---: | :--- | ---: |",
    ])
    for sp in stats_pairs:
        md.append(f"| `{sp['regime']}` | `{sp['comparison']}` | {sp['diff_pp']:+.3f} | `[{sp['ci95_lo_pp']:+.3f}, {sp['ci95_hi_pp']:+.3f}]` | {sp['wilcoxon_p']:.4g} |")

    md_p = OUT_DIR / "WP5_TRACK_D_REPORT.md"
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")

    man = {
        "schema_version": "avid-wp5-track-d-manifest-v1",
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in (csv_p, json_p, md_p, OUT_DIR / "WP5_TRACK_D_PROTOCOL.md")
        },
    }
    (OUT_DIR / "sha256_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"[track-d] Done in {summary['elapsed_seconds']:.1f}s -> {OUT_DIR}")
    print(f"[track-d] summary sha256={man['files'][json_p.name]['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
