#!/usr/bin/env python3
"""WP5 Track C — Out-of-Distribution (OOD) Distribution-Shift & Zero-Retrain Adaptation Benchmark.

Compares frozen supervised decoders (exact source-domain Bayes LUT + pure-NumPy MLP, GNN,
LSTM, and Self-Attention/Transformer trained strictly on source-domain labeled shots) against
online adaptive AVID controllers (`avid_eb_heuristic`, `joint_dp_proj`, `r2d2_v2_frozen_82d`,
pure-RL `r2d2_arm0_dense`, pure-RL `r2d2_arm3_5stage`, plus explicitly labeled N=256
`hybrid_ab` calibrated arms) on the IDENTICAL per-round `(s_x, err_z, logical_z)` test streams.

Four controlled OOD shifts (d=3, rotated [[9,1,3]] CSS, 20 disjoint test seeds x 4,096 rounds):
  1. unseen_pairs   : source=correlated(4,5) -> test=heldout_multi_pair_12_67
  2. alias_flip     : source=correlated(4,5) -> test=alias_single_hot_matched (Z3 replaces 4,5)
  3. abrupt_burst   : source=stationary      -> test=stat(0..3) -> pairs(1,2)+(6,7)(4..11) -> stat(12..15)
  4. migrating_pair : source=correlated(4,5) -> test=(4,5)->(3,4)->(1,2)->(6,7) (4 epochs each)
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from layer3.inference.labeled_fit import fit_rule_a
from simulation.reference.noise_model.logical_class_distribution import LogicalClassDistributionEngine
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

OUT_DIR = REPO_ROOT / "dataset" / "wp5_six_model_ablation" / "track_c_ood_shift"
TEST_SEEDS = list(range(41000, 41020))  # 20 disjoint seeds
TRAIN_SEEDS = list(range(40000, 40048))  # 48 source-domain train trajectories
RL_SEEDS = (2026, 2027, 2028)
NUM_EPOCHS = 16
WIN_ROUNDS = 256
GAMMA = 0.96

_ENGINE = LogicalClassDistributionEngine("X")
_Z_LOGICAL_MASK = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Noise profiles (matched to avid_daemon.cpp / canonical d=3 model)
# ---------------------------------------------------------------------------
def _base_theta(p_z: float = 0.008, p_zz: float = 0.002) -> np.ndarray:
    th = np.full(21, p_z, dtype=np.float64)
    th[9:] = p_zz
    return th


def _alias_match_rate(p_s: float, p_p: float, p_b: float) -> float:
    return float((p_s + p_p + p_b - 2 * p_s * p_p - 2 * p_s * p_b - 2 * p_p * p_b + 4 * p_s * p_p * p_b - p_b) / (1.0 - 2.0 * p_b))


def theta_stationary() -> np.ndarray:
    return _base_theta(0.008, 0.002)


def theta_correlated_45() -> np.ndarray:
    th = _base_theta(0.008, 0.002)
    th[4] = 0.055
    th[9 + 3] = 0.075  # pair (4,5)
    return th


def theta_heldout_12_67() -> np.ndarray:
    th = _base_theta(0.008, 0.002)
    th[1] = 0.042
    th[2] = 0.042
    th[6] = 0.045
    th[7] = 0.045
    th[9 + 1] = 0.078  # pair (1,2)
    th[9 + 4] = 0.082  # pair (6,7)
    return th


def theta_alias_single_3() -> np.ndarray:
    th = _base_theta(0.008, 0.002)
    th[4] = 0.055
    th[3] = _alias_match_rate(0.008, 0.075, 0.002)
    return th


def theta_pair(pair_idx: int) -> np.ndarray:
    th = _base_theta(0.008, 0.002)
    i, j = CROSSTALK_PAIRS[pair_idx]
    th[i] = 0.052
    th[j] = 0.052
    th[9 + pair_idx] = 0.080
    return th


def shift_theta_schedule(shift_id: str) -> Tuple[str, List[np.ndarray], str]:
    """Returns (source_name, list_of_16_test_theta_z, source_regime_tag)."""
    if shift_id == "unseen_pairs":
        return "correlated_45", [theta_heldout_12_67() for _ in range(NUM_EPOCHS)], "zz_crosstalk"
    if shift_id == "alias_flip":
        return "correlated_45", [theta_alias_single_3() for _ in range(NUM_EPOCHS)], "zz_crosstalk"
    if shift_id == "abrupt_burst":
        seq = [theta_stationary()] * 4 + [theta_heldout_12_67()] * 8 + [theta_stationary()] * 4
        return "stationary", seq, "gaussian_stationary"
    if shift_id == "migrating_pair":
        # Pairs: (4,5)->idx 3, (3,4)->idx 2, (1,2)->idx 1, (6,7)->idx 4
        seq = [theta_pair(3)] * 4 + [theta_pair(2)] * 4 + [theta_pair(1)] * 4 + [theta_pair(4)] * 4
        return "correlated_45", seq, "zz_crosstalk"
    raise ValueError(f"Unknown shift_id: {shift_id}")


def logical_z_bits(err_z_mask: np.ndarray) -> np.ndarray:
    """Logical Z parity = q0 ^ q3 ^ q6."""
    ez = err_z_mask.astype(np.uint16)
    return (((ez >> 0) ^ (ez >> 3) ^ (ez >> 6)) & 1).astype(np.uint8)


def sx_bits_matrix(sx: np.ndarray) -> np.ndarray:
    s = sx.astype(np.uint8)[:, None]
    return ((s >> np.arange(4, dtype=np.uint8)[None, :]) & 1).astype(np.float64)


def wilson_veto_mask(counts_sl: np.ndarray) -> int:
    """Exact replica of avid_daemon.cpp Wilson 95% upper-bound veto on static LUT failures."""
    z = 1.959963984540054
    z2 = z * z
    mask = 0
    for g in range(1, 16):
        n = int(counts_sl[g, 0] + counts_sl[g, 1])
        if n <= 0:
            continue
        static_corr = int(STATIC_LUT_Z[g])
        static_l = ((static_corr >> 0) ^ (static_corr >> 3) ^ (static_corr >> 6)) & 1
        # Static fails when true logical != static_l
        k = int(counts_sl[g, 1 - static_l])
        p = k / n
        denom = 1.0 + z2 / n
        center = (p + z2 / (2.0 * n)) / denom
        half = z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
        if (center + half) < 0.5:
            mask |= 1 << g
    return mask


# ---------------------------------------------------------------------------
# Helpers: stats, hashing, bootstrap
# ---------------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_bootstrap_ci(a: List[float], b: List[float], n_boot: int = 5000, seed: int = 20261226) -> Tuple[float, float, float]:
    diff_pp = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff_pp.size, size=(n_boot, diff_pp.size))
    boots = diff_pp[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(diff_pp.mean()), float(lo), float(hi)


def safe_wilcoxon(a: List[float], b: List[float]) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x * x * x)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x * x * x)
    t = np.tanh(u)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x)


# ---------------------------------------------------------------------------
# Pure-NumPy Frozen Supervised Decoders (trained strictly on source domain)
# ---------------------------------------------------------------------------
class AdamOpt:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 0.01) -> None:
        self.lr = lr
        self.t = 0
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


def _train_mlp(sx_all: np.ndarray, y_all: np.ndarray, seed: int = 101) -> Callable[[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    prev = np.concatenate([np.zeros(1, dtype=np.uint8), sx_all[:-1]])
    X = np.concatenate([sx_bits_matrix(sx_all), sx_bits_matrix(prev)], axis=1)  # (N, 8)
    y = y_all.astype(np.float64)
    H = 24
    p = {
        "W1": rng.normal(0, np.sqrt(2 / 8), (8, H)), "b1": np.zeros(H),
        "W2": rng.normal(0, np.sqrt(2 / H), (H, H)), "b2": np.zeros(H),
        "W3": rng.normal(0, np.sqrt(1 / H), (H,)), "b3": np.zeros(1),
    }
    opt = AdamOpt(p, lr=0.015)
    n = X.shape[0]
    for _ in range(140):
        idx = rng.integers(0, n, size=512)
        xb, yb = X[idx], y[idx]
        z1 = xb @ p["W1"] + p["b1"]; h1 = _gelu(z1)
        z2 = h1 @ p["W2"] + p["b2"]; h2 = _gelu(z2)
        logits = h2 @ p["W3"] + p["b3"][0]
        dl = (_sigmoid(logits) - yb) / len(idx)
        g = {
            "W3": h2.T @ dl, "b3": np.array([dl.sum()]),
        }
        dh2 = dl[:, None] * p["W3"][None, :]
        dz2 = dh2 * _gelu_grad(z2)
        g["W2"] = h1.T @ dz2; g["b2"] = dz2.sum(axis=0)
        dh1 = dz2 @ p["W2"].T
        dz1 = dh1 * _gelu_grad(z1)
        g["W1"] = xb.T @ dz1; g["b1"] = dz1.sum(axis=0)
        opt.step(p, g)

    def predict(sx_te: np.ndarray) -> np.ndarray:
        pv = np.concatenate([np.zeros(1, dtype=np.uint8), sx_te[:-1]])
        Xt = np.concatenate([sx_bits_matrix(sx_te), sx_bits_matrix(pv)], axis=1)
        h1 = _gelu(Xt @ p["W1"] + p["b1"])
        h2 = _gelu(h1 @ p["W2"] + p["b2"])
        return (h2 @ p["W3"] + p["b3"][0] >= 0.0).astype(np.uint8)

    return predict


def _build_bipartite_incidence() -> np.ndarray:
    """[[9,1,3]] rotated CSS X-stabilizer check-to-qubit incidence H_x [4, 9]."""
    H = np.zeros((4, 9), dtype=np.float64)
    for q in range(9):
        sig = int(EVENT_SIGS_X[q])
        for c in range(4):
            if (sig >> c) & 1:
                H[c, q] = 1.0
    return H


def _train_gnn(sx_all: np.ndarray, y_all: np.ndarray, seed: int = 202) -> Callable[[np.ndarray], np.ndarray]:
    """Pure-NumPy bipartite check<->qubit message-passing GNN trained via BCE on source domain."""
    rng = np.random.default_rng(seed)
    Hx = _build_bipartite_incidence()  # (4, 9)
    Hx_norm = Hx / np.maximum(Hx.sum(axis=0, keepdims=True), 1.0)
    H = 16
    p = {
        "Wc": rng.normal(0, 0.35, (1, H)), "bc": np.zeros(H),
        "Wmp1": rng.normal(0, np.sqrt(1 / H), (H, H)),
        "Wq": rng.normal(0, 0.25, (9, H)),  # learnable qubit structural embeddings
        "Wmp2": rng.normal(0, np.sqrt(1 / H), (H, H)),
        "Wout": rng.normal(0, np.sqrt(1 / (9 * H)), (9 * H,)), "bout": np.zeros(1),
    }
    opt = AdamOpt(p, lr=0.012)
    bits = sx_bits_matrix(sx_all)  # (N, 4)
    y = y_all.astype(np.float64)
    n = bits.shape[0]
    for _ in range(140):
        idx = rng.integers(0, n, size=256)
        cb, yb = bits[idx], y[idx]  # (B, 4)
        # Check embeddings
        zc = cb[:, :, None] * p["Wc"][None, :, :] + p["bc"][None, None, :]  # (B, 4, H)
        hc = np.tanh(zc)
        # Message check -> qubit
        mq = np.einsum("cq,bch->bqh", Hx_norm, hc)  # (B, 9, H)
        zq = mq @ p["Wmp1"] + p["Wq"][None, :, :]
        hq = np.tanh(zq)
        # Round-2 message qubit -> check -> qubit
        mc2 = np.einsum("cq,bqh->bch", Hx / np.maximum(Hx.sum(axis=1, keepdims=True), 1.0), hq)
        mq2 = np.einsum("cq,bch->bqh", Hx_norm, mc2) @ p["Wmp2"]
        zq2 = hq + mq2
        hq2 = np.tanh(zq2)
        flat = hq2.reshape(len(idx), -1)
        logits = flat @ p["Wout"] + p["bout"][0]
        dl = (_sigmoid(logits) - yb) / len(idx)
        g = {"Wout": flat.T @ dl, "bout": np.array([dl.sum()])}
        dhq2 = (dl[:, None] * p["Wout"][None, :]).reshape(len(idx), 9, H)
        dzq2 = dhq2 * (1.0 - hq2 * hq2)
        mc2_flat = np.einsum("cq,bch->bqh", Hx_norm, mc2)
        g["Wmp2"] = np.einsum("bqh,bqk->hk", mc2_flat, dzq2)
        dmc2 = np.einsum("cq,bqh->bch", Hx_norm, dzq2 @ p["Wmp2"].T)
        dhq = dzq2 + np.einsum("cq,bch->bqh", Hx / np.maximum(Hx.sum(axis=1, keepdims=True), 1.0), dmc2)
        dzq = dhq * (1.0 - hq * hq)
        g["Wmp1"] = np.einsum("bqh,bqk->hk", mq, dzq)
        g["Wq"] = dzq.sum(axis=0)
        dhc = np.einsum("cq,bqh->bch", Hx_norm, dzq @ p["Wmp1"].T)
        dzc = dhc * (1.0 - hc * hc)
        g["Wc"] = np.array([[(cb[:, :, None] * dzc).sum(axis=(0, 1))]])[0]
        g["bc"] = dzc.sum(axis=(0, 1))
        opt.step(p, g)

    def predict(sx_te: np.ndarray) -> np.ndarray:
        cb = sx_bits_matrix(sx_te)
        hc = np.tanh(cb[:, :, None] * p["Wc"][None, :, :] + p["bc"][None, None, :])
        mq = np.einsum("cq,bch->bqh", Hx_norm, hc)
        hq = np.tanh(mq @ p["Wmp1"] + p["Wq"][None, :, :])
        mc2 = np.einsum("cq,bqh->bch", Hx / np.maximum(Hx.sum(axis=1, keepdims=True), 1.0), hq)
        hq2 = np.tanh(hq + np.einsum("cq,bch->bqh", Hx_norm, mc2) @ p["Wmp2"])
        logits = hq2.reshape(len(sx_te), -1) @ p["Wout"] + p["bout"][0]
        return (logits >= 0.0).astype(np.uint8)

    return predict


def _train_seq_lstm(sx_all: np.ndarray, y_all: np.ndarray, seed: int = 303) -> Callable[[np.ndarray], np.ndarray]:
    """4-round temporal sequence recurrent decoder (GRU/LSTM-family cell) trained via BPTT/BCE."""
    rng = np.random.default_rng(seed)
    L, H = 4, 20
    bits = sx_bits_matrix(sx_all)  # (N, 4)
    y = y_all.astype(np.float64)
    p = {
        "Wz": rng.normal(0, 0.25, (4 + H, H)), "bz": np.zeros(H),
        "Wr": rng.normal(0, 0.25, (4 + H, H)), "br": np.zeros(H),
        "Wh": rng.normal(0, 0.25, (4 + H, H)), "bh": np.zeros(H),
        "Wo": rng.normal(0, np.sqrt(1 / H), (H,)), "bo": np.zeros(1),
    }
    opt = AdamOpt(p, lr=0.015)
    n = bits.shape[0]
    for _ in range(130):
        idx = rng.integers(L - 1, n, size=256)
        seq = np.stack([bits[idx - (L - 1 - k)] for k in range(L)], axis=1)  # (B, L, 4)
        yb = y[idx]
        h = np.zeros((len(idx), H))
        cache = []
        for t in range(L):
            xh = np.concatenate([seq[:, t], h], axis=1)
            z = _sigmoid(xh @ p["Wz"] + p["bz"])
            r = _sigmoid(xh @ p["Wr"] + p["br"])
            ch_in = np.concatenate([seq[:, t], r * h], axis=1)
            cand = np.tanh(ch_in @ p["Wh"] + p["bh"])
            h_next = (1.0 - z) * h + z * cand
            cache.append((h, xh, z, r, ch_in, cand))
            h = h_next
        logits = h @ p["Wo"] + p["bo"][0]
        dl = (_sigmoid(logits) - yb) / len(idx)
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Wo"] = h.T @ dl
        g["bo"] = np.array([dl.sum()])
        dh = dl[:, None] * p["Wo"][None, :]
        for t in range(L - 1, -1, -1):
            h_prev, xh, z, r, ch_in, cand = cache[t]
            dcand = dh * z * (1.0 - cand * cand)
            g["Wh"] += ch_in.T @ dcand
            g["bh"] += dcand.sum(axis=0)
            dchin = dcand @ p["Wh"].T
            dr = dchin[:, 4:] * h_prev * r * (1.0 - r)
            g["Wr"] += xh.T @ dr
            g["br"] += dr.sum(axis=0)
            dz = dh * (cand - h_prev) * z * (1.0 - z)
            g["Wz"] += xh.T @ dz
            g["bz"] += dz.sum(axis=0)
            dh = dh * (1.0 - z) + dchin[:, 4:] * r + dz @ p["Wz"][4:].T + dr @ p["Wr"][4:].T
        opt.step(p, g)

    def predict(sx_te: np.ndarray) -> np.ndarray:
        bt = sx_bits_matrix(sx_te)
        pad = np.vstack([np.zeros((L - 1, 4)), bt])
        h = np.zeros((len(sx_te), H))
        for k in range(L):
            xt = pad[k : k + len(sx_te)]
            xh = np.concatenate([xt, h], axis=1)
            z = _sigmoid(xh @ p["Wz"] + p["bz"])
            r = _sigmoid(xh @ p["Wr"] + p["br"])
            cand = np.tanh(np.concatenate([xt, r * h], axis=1) @ p["Wh"] + p["bh"])
            h = (1.0 - z) * h + z * cand
        return (h @ p["Wo"] + p["bo"][0] >= 0.0).astype(np.uint8)

    return predict


def _train_seq_attn(sx_all: np.ndarray, y_all: np.ndarray, seed: int = 404) -> Callable[[np.ndarray], np.ndarray]:
    """4-round single-head causal self-attention/transformer encoder trained via BCE."""
    rng = np.random.default_rng(seed)
    L, D = 4, 16
    bits = sx_bits_matrix(sx_all)
    y = y_all.astype(np.float64)
    p = {
        "We": rng.normal(0, 0.35, (4, D)), "pe": rng.normal(0, 0.1, (L, D)),
        "Wq": rng.normal(0, 0.25, (D, D)), "Wk": rng.normal(0, 0.25, (D, D)), "Wv": rng.normal(0, 0.25, (D, D)),
        "Wo": rng.normal(0, np.sqrt(1 / D), (D,)), "bo": np.zeros(1),
    }
    opt = AdamOpt(p, lr=0.015)
    n = bits.shape[0]
    for _ in range(130):
        idx = rng.integers(L - 1, n, size=256)
        seq = np.stack([bits[idx - (L - 1 - k)] for k in range(L)], axis=1)  # (B, L, 4)
        yb = y[idx]
        x = seq @ p["We"] + p["pe"][None, :, :]  # (B, L, D)
        q = x[:, -1, :] @ p["Wq"]                # (B, D)
        k = x @ p["Wk"]                          # (B, L, D)
        v = x @ p["Wv"]                          # (B, L, D)
        scores = np.einsum("bd,bld->bl", q, k) / np.sqrt(D)
        s_shift = scores - scores.max(axis=1, keepdims=True)
        att = np.exp(s_shift) / np.exp(s_shift).sum(axis=1, keepdims=True)
        ctx = np.einsum("bl,bld->bd", att, v)
        rep = x[:, -1, :] + ctx
        logits = rep @ p["Wo"] + p["bo"][0]
        dl = (_sigmoid(logits) - yb) / len(idx)
        drep = dl[:, None] * p["Wo"][None, :]
        dctx = drep
        dv = att[:, :, None] * dctx[:, None, :]
        datt = np.einsum("bd,bld->bl", dctx, v)
        ds = att * (datt - (att * datt).sum(axis=1, keepdims=True)) / np.sqrt(D)
        dq = np.einsum("bl,bld->bd", ds, k)
        dk = ds[:, :, None] * q[:, None, :]
        dx = dk @ p["Wk"].T + dv @ p["Wv"].T
        dx[:, -1, :] += drep + dq @ p["Wq"].T
        g = {
            "Wo": rep.T @ dl, "bo": np.array([dl.sum()]),
            "Wv": np.einsum("bld,blk->dk", x, dv),
            "Wk": np.einsum("bld,blk->dk", x, dk),
            "Wq": x[:, -1, :].T @ dq,
            "We": np.einsum("blf,bld->fd", seq, dx),
            "pe": dx.sum(axis=0),
        }
        opt.step(p, g)

    def predict(sx_te: np.ndarray) -> np.ndarray:
        bt = sx_bits_matrix(sx_te)
        pad = np.vstack([np.zeros((L - 1, 4)), bt])
        seq = np.stack([pad[k : k + len(sx_te)] for k in range(L)], axis=1)
        x = seq @ p["We"] + p["pe"][None, :, :]
        q = x[:, -1, :] @ p["Wq"]
        k = x @ p["Wk"]
        v = x @ p["Wv"]
        scores = np.einsum("bd,bld->bl", q, k) / np.sqrt(D)
        s_shift = scores - scores.max(axis=1, keepdims=True)
        att = np.exp(s_shift) / np.exp(s_shift).sum(axis=1, keepdims=True)
        rep = x[:, -1, :] + np.einsum("bl,bld->bd", att, v)
        return (rep @ p["Wo"] + p["bo"][0] >= 0.0).astype(np.uint8)

    return predict


def _train_source_bayes_lut(sx_all: np.ndarray, y_all: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    lut = np.zeros(16, dtype=np.uint8)
    for g in range(16):
        mask = sx_all == g
        if mask.any():
            lut[g] = 1 if y_all[mask].mean() >= 0.5 else 0
    return lambda sx_te: lut[sx_te & 0xF]


def build_source_training_pool(source_name: str, seed_offset: int = 0) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    th_src = theta_correlated_45() if source_name == "correlated_45" else theta_stationary()
    rng = np.random.default_rng(77000 + seed_offset)
    sx_l, y_l = [], []
    for _ in TRAIN_SEEDS:
        w = sample_d3_circuit_window(rng, th_src, _base_theta(0.005, 0.001), window_rounds=NUM_EPOCHS * WIN_ROUNDS)
        sx_l.append(w["sx"].astype(np.uint8))
        y_l.append(logical_z_bits(w["err_z"]))
    return np.concatenate(sx_l), np.concatenate(y_l), [th_src] * NUM_EPOCHS


# ---------------------------------------------------------------------------
# Pure-RL Training (Arm 0 dense-only vs Arm 3 full 5-stage verifier reward)
# ---------------------------------------------------------------------------
def _op_risk(post: Dict[str, Any], action_id: int) -> Tuple[float, float]:
    pm = np.asarray(post["posterior_mean_21"], dtype=np.float64)
    pv = np.asarray(post["posterior_var_21"], dtype=np.float64)
    hx = np.asarray(post["hist_x_16"], dtype=np.float64)
    non_triv = 1.0 - float(hx[0])
    pair_s = float(ACTION_DEFINITIONS[action_id]["pair_weight_scale"])
    mismatch = abs(pair_s - float(np.clip(np.max(pm[9:21]) / 0.04, 0.0, 1.3)))
    return float(np.clip(0.35 * non_triv + 0.08 * mismatch, 0.0, 1.0)), float(np.clip(1.0 / (1.0 + 200.0 * float(np.mean(pv))), 0.05, 0.99))


def train_source_rl_pair(source_name: str, source_regime: str) -> Tuple[List[R2D2Network], List[R2D2Network]]:
    """Train Arm 0 (dense only) & Arm 3 (5-stage verifier reward) strictly on source domain (3 seeds)."""
    th_src = theta_correlated_45() if source_name == "correlated_45" else theta_stationary()
    resp = resolve_regime_responsibilities(regime=source_regime)
    regime_vec = np.array([resp[r] for r in CANONICAL_REGIMES], dtype=np.float64)
    rng = np.random.default_rng(91000 if source_name == "correlated_45" else 92000)

    eps_data = []
    for sd in TRAIN_SEEDS[:32]:
        adapter = _StandaloneSyndromeLaplaceAdapter(temporal_beta=0.55)
        ob = ObservationBuilder(max_config_age_epochs=16)
        e_rng = np.random.default_rng(sd + 313)
        cw = sample_d3_circuit_window(e_rng, th_src, _base_theta(0.005, 0.001), window_rounds=WIN_ROUNDS)
        p0 = adapter.step_from_syndrome_windows(cw["sx"], cw["sz"], recalibrate=False)
        obs = ob.build_from_posterior_and_syndromes(p0, syndromes_x=cw["sx"], syndromes_z=cw["sz"])["observation_82"].astype(np.float64)
        obs_l, act_l, rd_l, dn_l, vobs_l, rp_l, alias_l = [], [], [], [], [], [], []
        prev_a = 0
        rp0, cf0 = _op_risk(p0, 0)
        vobs_l.append(build_operational_verifier_obs(
            risk_before=rp0, risk_after=rp0, risk_confidence=cf0, switch_rate=0.0,
            missed_adaptation=0.0, commit_valid=1.0, cal_time_us=0.0, infer_time_us=30.0,
            commit_time_us=0.0, regime_vec=regime_vec,
        ))
        rp_l.append(rp0)
        for k in range(NUM_EPOCHS):
            act = int(rng.integers(0, 6)) if rng.random() < 0.55 else (2 if source_name == "correlated_45" else 0)
            spec = ACTION_DEFINITIONS[act]
            adapter.configure_from_action(float(spec["temporal_beta"]), recalibrate=bool(spec["recalibrate"]))
            pa = adapter.step_from_syndrome_windows(cw["sx"], cw["sz"], recalibrate=bool(spec["recalibrate"]))
            pm = np.asarray(pa["posterior_mean_21"], dtype=np.float64)
            wq = project_q78_weights_d3(pm[:9], pm[9:], float(spec["pair_weight_scale"]), fallback=bool(spec["fallback"]))
            corr = decode_window_minsum_osd0_z(cw["sx"], w_q78=wq, bp_iterations=int(spec["bp_iterations"]))
            na = count_logical_z_failures(cw["err_z"], corr)
            ns = count_logical_z_failures(cw["err_z"], STATIC_LUT_Z[cw["sx"]])
            rd = float(compute_noise_aware_reward(
                action_id=act, qubit_gains=np.zeros(9), ler_action=na / WIN_ROUNDS, ler_reference=ns / WIN_ROUNDS,
                regime=source_regime, prev_action_id=prev_a, in_burst=(source_name == "correlated_45"),
            )["reward/total_reward"])
            obs_l.append(obs.copy()); act_l.append(act); rd_l.append(rd); dn_l.append(1.0 if k == NUM_EPOCHS - 1 else 0.0)
            alias_l.append(bool(float(spec["pair_weight_scale"]) >= 1.15 and float(np.max(pm[9:21])) < 0.022 and not spec["fallback"]))
            sw = 1.0 if act != prev_a else 0.0
            ob.record_action_update(config_changed=(act != prev_a))
            if k < NUM_EPOCHS - 1:
                cw = sample_d3_circuit_window(e_rng, th_src, _base_theta(0.005, 0.001), window_rounds=WIN_ROUNDS)
                pn = adapter.step_from_syndrome_windows(cw["sx"], cw["sz"], recalibrate=False)
                obs = ob.build_from_posterior_and_syndromes(pn, syndromes_x=cw["sx"], syndromes_z=cw["sz"])["observation_82"].astype(np.float64)
                rpn, cfn = _op_risk(pn, act)
            else:
                rpn, cfn = _op_risk(pa, act)
            vobs_l.append(build_operational_verifier_obs(
                risk_before=rp_l[-1], risk_after=rpn, risk_confidence=cfn, switch_rate=sw,
                missed_adaptation=0.0, commit_valid=1.0,
                cal_time_us=250.0 if spec["recalibrate"] else 0.0,
                infer_time_us=22.0 * int(spec["bp_iterations"]),
                commit_time_us=45.0 if sw > 0 else 0.0,
                regime_vec=regime_vec,
            ))
            rp_l.append(rpn)
            prev_a = act
        eps_data.append({
            "obs": np.stack(obs_l), "actions": np.asarray(act_l, dtype=np.int64),
            "rd": np.asarray(rd_l, dtype=np.float64), "dones": np.asarray(dn_l, dtype=np.float64),
            "vobs": vobs_l, "rp": rp_l, "alias": alias_l,
        })

    # Fit 5-stage verifier reward strictly on source train episodes
    proc = FiveStageVerifierRewardProcessor(hidden_dim=32, num_graph_blocks=2, gamma=GAMMA, phi_max=0.50, lambda_s=0.25, lambda_p=0.40, seed=2026)
    tgts = []
    for ep in eps_data:
        running = 0.0
        arr = [0.0] * NUM_EPOCHS
        for t in range(NUM_EPOCHS - 1, -1, -1):
            running = (ep["rp"][t] - ep["rp"][t + 1]) + GAMMA * running
            arr[t] = float(np.clip(running, -0.45, 0.45))
        tgts.append(arr)
    proc.fit_and_freeze_potential([e["vobs"][:-1] for e in eps_data], tgts, l2=2.0)

    r3_list = []
    for ep in eps_data:
        mem = proc.stage4.init_state(1)
        out = np.zeros_like(ep["rd"])
        for t in range(NUM_EPOCHS):
            res, mem = proc.step_reward(
                r_dense=float(ep["rd"][t]), obs_curr=ep["vobs"][t], obs_next=ep["vobs"][t + 1],
                mem_curr=mem, done=(ep["dones"][t] > 0.5), unvetoed_alias_flag=ep["alias"][t],
            )
            out[t] = res["r_total"]
        r3_list.append(out)

    def _fit_nets(rews: List[np.ndarray]) -> List[R2D2Network]:
        nets = []
        for sd in RL_SEEDS:
            net = R2D2Network(input_dim=82, hidden_dim=64, num_actions=6, num_qubits=9, seed=sd)
            tm = TargetNetworkManager(online_net=net, sync_interval=25, tau=1.0)
            rep = PrioritizedSequenceReplayBuffer(capacity=2048, alpha=0.6, eta=0.9, seed=sd)
            for ep, rw in zip(eps_data, rews):
                segs = slice_episode_into_segments(
                    obs=ep["obs"], actions=ep["actions"], rewards=rw, dones=ep["dones"],
                    target_gains=np.zeros((NUM_EPOCHS, 9)), optimal_actions=np.zeros(NUM_EPOCHS, dtype=np.int64),
                    h_states=np.zeros((NUM_EPOCHS, 64)), c_states=np.zeros((NUM_EPOCHS, 64)),
                    burn_in_steps=4, unroll_steps=4, n_step_td=3, stride=2,
                    family=source_regime, seed=sd, trajectory_id=f"{source_name}_{sd}",
                )
                for s in segs:
                    rep.add(s)
            am = {k: np.zeros_like(v) for k, v in net.parameters().items()}
            av = {k: np.zeros_like(v) for k, v in net.parameters().items()}
            for st in range(1, 91):
                batch, idxs, iw = rep.sample(16, beta=min(1.0, 0.4 + 0.6 * st / 90))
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

    return _fit_nets([e["rd"] for e in eps_data]), _fit_nets(r3_list)


# ---------------------------------------------------------------------------
# Evaluation on shared per-round streams
# ---------------------------------------------------------------------------
def _apply_veto_to_weights(w_base: np.ndarray, w_proj: np.ndarray, theta: np.ndarray, veto_mask: int) -> np.ndarray:
    """Block pair projection on vetoed syndromes cleanly (matches noise_model.cpp:621 semantics)."""
    # For Q7.8 weights on d=3, if g=4 (Z3 vs Z4Z5) is vetoed, keep Z3 at base weight & Z4,Z5 at base weight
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


def evaluate_shift(
    shift_id: str,
    sup_models: Dict[str, Callable[[np.ndarray], np.ndarray]],
    arm0_nets: List[R2D2Network],
    arm3_nets: List[R2D2Network],
    frozen_v2: R2D2Network,
) -> Dict[str, Any]:
    src_name, theta_seq, _src_reg = shift_theta_schedule(shift_id)
    # Pre-generate shared per-round test streams (identical across ALL models!)
    streams: List[List[Dict[str, np.ndarray]]] = []
    oracle_traj: List[float] = []
    static_traj: List[float] = []
    sup_traj: Dict[str, List[float]] = {k: [] for k in sup_models}
    phase_static = [0, 0, 0]  # for abrupt_burst: ep 0-3, 4-11, 12-15
    phase_oracle = [0, 0, 0]
    phase_sup = {k: [0, 0, 0] for k in sup_models}
    phase_cnt = [0, 0, 0]

    # Exact oracle LUT per epoch
    oracle_luts = []
    for th in theta_seq:
        j = _ENGINE.compute_joint_distribution(th)
        oracle_luts.append((j[:, 1] >= j[:, 0]).astype(np.uint8))

    # Calibrated round-0 counts_sl (N=256 on disjoint calibration RNG, ONLY used by +hybrid_ab256!)
    cal_counts_per_seed: List[np.ndarray] = []
    for sd in TEST_SEEDS:
        e_rng = np.random.default_rng(sd + 555)
        wins = []
        or_f = st_f = 0
        sup_f = {k: 0 for k in sup_models}
        for ep_k in range(NUM_EPOCHS):
            w = sample_d3_circuit_window(e_rng, theta_seq[ep_k], _base_theta(0.005, 0.001), window_rounds=WIN_ROUNDS)
            wins.append(w)
            lz = logical_z_bits(w["err_z"])
            ph = 0 if ep_k < 4 else (1 if ep_k < 12 else 2)
            phase_cnt[ph] += WIN_ROUNDS
            oe = int(np.sum(oracle_luts[ep_k][w["sx"]] != lz))
            se = int(count_logical_z_failures(w["err_z"], STATIC_LUT_Z[w["sx"]]))
            or_f += oe; st_f += se
            phase_oracle[ph] += oe; phase_static[ph] += se
            for mk, fn in sup_models.items():
                fe = int(np.sum(fn(w["sx"].astype(np.uint8)) != lz))
                sup_f[mk] += fe
                phase_sup[mk][ph] += fe
        streams.append(wins)
        oracle_traj.append(or_f / (NUM_EPOCHS * WIN_ROUNDS))
        static_traj.append(st_f / (NUM_EPOCHS * WIN_ROUNDS))
        for mk in sup_models:
            sup_traj[mk].append(sup_f[mk] / (NUM_EPOCHS * WIN_ROUNDS))

        c_rng = np.random.default_rng(100_000_000 + sd)
        cw = sample_d3_circuit_window(c_rng, theta_seq[0], _base_theta(0.005, 0.001), window_rounds=256)
        c_sl = np.zeros((16, 2), dtype=np.int64)
        for s_val, l_val in zip(cw["sx"], logical_z_bits(cw["err_z"])):
            c_sl[int(s_val), int(l_val)] += 1
        cal_counts_per_seed.append(c_sl)

    # Evaluate online adaptive AVID controllers using REAL 16-bin / 32-state fit_rule_a + Q7.8 BP + OSD-0
    ctrl_names = [
        "avid_eb_heuristic",
        "joint_dp_proj",
        "r2d2_v2_frozen_82d",
        "r2d2_arm0_dense",
        "r2d2_arm3_5stage",
        "joint_dp_proj+hybrid_ab256",
        "r2d2_arm3+hybrid_ab256",
    ]
    ctrl_traj: Dict[str, List[float]] = {c: [] for c in ctrl_names}
    ctrl_phase: Dict[str, List[int]] = {c: [0, 0, 0] for c in ctrl_names}
    ctrl_sw: Dict[str, List[float]] = {c: [] for c in ctrl_names}

    # Precompute unlabeled & hybrid-256 MAP theta fits per (seed, epoch) from cumulative EMA window
    # This makes the exact Layer-3 L-BFGS fit apples-to-apples and fast!
    zeros_sl = np.zeros((16, 2), dtype=np.float64)
    unlab_thetas: List[List[np.ndarray]] = []
    hyb_thetas: List[List[np.ndarray]] = []
    veto_masks: List[int] = []
    for si, wins in enumerate(streams):
        vm = wilson_veto_mask(cal_counts_per_seed[si])
        veto_masks.append(vm)
        ema_h = np.zeros(16, dtype=np.float64)
        ut_ep, ht_ep = [], []
        for ep_k in range(NUM_EPOCHS):
            h_cur = np.bincount(wins[ep_k]["sx"].astype(np.int64), minlength=16).astype(np.float64)
            ema_h = h_cur if ep_k == 0 else (0.55 * ema_h + 0.45 * h_cur)
            # For abrupt_burst/migrating_pair, reset EMA when jump is large (matches avid_daemon density_jump check)
            if ep_k > 0:
                prev_non = 1.0 - float(np.bincount(wins[ep_k - 1]["sx"].astype(np.int64), minlength=16)[0]) / WIN_ROUNDS
                cur_non = 1.0 - float(h_cur[0]) / WIN_ROUNDS
                if abs(cur_non - prev_non) >= 0.06:
                    ema_h = h_cur
            ru = fit_rule_a(zeros_sl, ema_h, lam=0.05, max_iter=35, with_laplace=False)
            rh = fit_rule_a(cal_counts_per_seed[si], ema_h, lam=0.05, max_iter=35, with_laplace=False)
            ut_ep.append(ru["theta"])
            ht_ep.append(rh["theta"])
        unlab_thetas.append(ut_ep)
        hyb_thetas.append(ht_ep)

    def _run_controller(cname: str, nets: Optional[List[R2D2Network]] = None, use_hybrid: bool = False, use_gains: bool = False) -> None:
        seeds_to_run = nets if nets is not None else [None]
        per_seed_trajs = []
        for net in seeds_to_run:
            t_list = []
            for si, wins in enumerate(streams):
                adapter = _StandaloneSyndromeLaplaceAdapter(temporal_beta=0.55)
                ob = ObservationBuilder(max_config_age_epochs=16)
                h = np.zeros(64); c = np.zeros(64); prev_a = 0
                f_tot = 0
                vm = veto_masks[si] if use_hybrid else 0
                for ep_k, w in enumerate(wins):
                    post = adapter.step_from_syndrome_windows(w["sx"], w["sz"], recalibrate=False)
                    obs = ob.build_from_posterior_and_syndromes(post, syndromes_x=w["sx"], syndromes_z=w["sz"])["observation_82"].astype(np.float64)
                    th_est = hyb_thetas[si][ep_k] if use_hybrid else unlab_thetas[si][ep_k]
                    gains = None
                    if cname.startswith("joint_dp_proj"):
                        act = 1  # pair_weight_scale=1.15, K=4 (matches joint_dp_proj)
                        ps, kp = 1.0, 4
                    elif cname == "avid_eb_heuristic":
                        mp = float(np.max(th_est[9:21]))
                        act = 4 if float(obs[79]) > 0.15 else (2 if mp > 0.035 else 1)
                        sp = ACTION_DEFINITIONS[act]
                        ps, kp = float(sp["pair_weight_scale"]), int(sp["bp_iterations"])
                    else:
                        assert net is not None
                        out = net.step(obs, h, c)
                        act = int(out["action_id"])
                        if use_gains:
                            gains = np.clip(1.0 + np.asarray(out["qubit_gains"], dtype=np.float64), 0.72, 1.28)
                        h, c = out["h_next"], out["c_next"]
                        sp = ACTION_DEFINITIONS[act]
                        ps, kp = float(sp["pair_weight_scale"]), int(sp["bp_iterations"])
                    if ep_k > 0:
                        ctrl_sw[cname].append(float(act != prev_a))
                    ob.record_action_update(config_changed=(act != prev_a))
                    prev_a = act
                    w_base = project_q78_weights_d3(th_est[:9], th_est[9:], pair_weight_scale=0.0, fallback=False)
                    w_proj = project_q78_weights_d3(th_est[:9], th_est[9:], pair_weight_scale=ps, qubit_gains=gains if ps > 0 else None, fallback=(act == 5))
                    w_use = _apply_veto_to_weights(w_base, w_proj, th_est, vm)
                    corr = decode_window_minsum_osd0_z(w["sx"], w_q78=w_use, bp_iterations=kp)
                    nf = int(count_logical_z_failures(w["err_z"], corr))
                    f_tot += nf
                    ph = 0 if ep_k < 4 else (1 if ep_k < 12 else 2)
                    ctrl_phase[cname][ph] += nf / len(seeds_to_run)
                t_list.append(f_tot / (NUM_EPOCHS * WIN_ROUNDS))
            per_seed_trajs.append(t_list)
        ctrl_traj[cname] = np.mean(per_seed_trajs, axis=0).tolist()

    _run_controller("avid_eb_heuristic")
    _run_controller("joint_dp_proj")
    _run_controller("r2d2_v2_frozen_82d", nets=[frozen_v2], use_gains=True)
    _run_controller("r2d2_arm0_dense", nets=arm0_nets)
    _run_controller("r2d2_arm3_5stage", nets=arm3_nets)
    _run_controller("joint_dp_proj+hybrid_ab256", use_hybrid=True)
    _run_controller("r2d2_arm3+hybrid_ab256", nets=arm3_nets, use_hybrid=True)

    # Assemble rows
    oracle_mean = float(np.mean(oracle_traj))
    arm3_tr = ctrl_traj["r2d2_arm3_5stage"]
    rows = []

    def _add(model_id: str, category: str, labels_te: str, traj: List[float], phases: List[float], sw: float = 0.0) -> None:
        m = float(np.mean(traj))
        d_a3, lo_a3, hi_a3 = paired_bootstrap_ci(arm3_tr, traj)
        p_a3 = safe_wilcoxon(arm3_tr, traj)
        rows.append({
            "shift": shift_id,
            "source_train": src_name,
            "model": model_id,
            "category": category,
            "test_labels": labels_te,
            "z_ler_pct": round(m * 100.0, 3),
            "regret_over_oracle_pp": round((m - oracle_mean) * 100.0, 3),
            "arm3_minus_model_pp": round(d_a3, 3),
            "ci95_lo_pp": round(lo_a3, 3),
            "ci95_hi_pp": round(hi_a3, 3),
            "wilcoxon_p_arm3_vs_model": round(p_a3, 6),
            "phase_prefix_pct": round(100.0 * phases[0] / max(1, phase_cnt[0]), 3),
            "phase_burst_pct": round(100.0 * phases[1] / max(1, phase_cnt[1]), 3),
            "phase_recovery_pct": round(100.0 * phases[2] / max(1, phase_cnt[2]), 3),
            "switch_rate": round(sw, 4),
        })

    _add("oracle_test_bayes_floor", "Oracle Ceiling", "oracle", oracle_traj, phase_oracle)
    _add("static_lut_z", "Static Baseline", "0", static_traj, phase_static)
    for mk in ("sup_source_bayes_lut", "sup_mlp_numpy", "sup_gnn_numpy", "sup_lstm_numpy", "sup_attn_numpy"):
        _add(mk, "Frozen Supervised", "0 (196k src)", sup_traj[mk], phase_sup[mk])
    for cn in ctrl_names:
        is_cal = "hybrid_ab256" in cn
        cat = "Calibrated Adaptive" if is_cal else "Online Adaptive"
        lbl = "256" if is_cal else "0"
        sw = float(np.mean(ctrl_sw[cn])) if ctrl_sw[cn] else 0.0
        _add(cn, cat, lbl, ctrl_traj[cn], ctrl_phase[cn], sw=sw)

    return {"shift": shift_id, "source": src_name, "oracle_floor_pct": round(oracle_mean * 100.0, 3), "rows": rows}


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen_v2, _ = load_r2d2_checkpoint_bin(REPO_ROOT / "checkpoints" / "v2" / "r2d2_v2_trained.bin", expected_version=2)

    # Cache source-domain models so correlated_45 is trained only once across Shifts 1, 2, 4
    sup_cache: Dict[str, Dict[str, Callable[[np.ndarray], np.ndarray]]] = {}
    rl_cache: Dict[str, Tuple[List[R2D2Network], List[R2D2Network]]] = {}

    all_rows: List[Dict[str, Any]] = []
    shift_summaries: List[Dict[str, Any]] = []

    for sh in ("unseen_pairs", "alias_flip", "abrupt_burst", "migrating_pair"):
        src_name, _tseq, src_reg = shift_theta_schedule(sh)
        if src_name not in sup_cache:
            print(f"[track-c] Training frozen supervised + pure-RL source models on '{src_name}'...")
            sx_tr, y_tr, _ = build_source_training_pool(src_name)
            sup_cache[src_name] = {
                "sup_source_bayes_lut": _train_source_bayes_lut(sx_tr, y_tr),
                "sup_mlp_numpy": _train_mlp(sx_tr, y_tr),
                "sup_gnn_numpy": _train_gnn(sx_tr, y_tr),
                "sup_lstm_numpy": _train_seq_lstm(sx_tr, y_tr),
                "sup_attn_numpy": _train_seq_attn(sx_tr, y_tr),
            }
            rl_cache[src_name] = train_source_rl_pair(src_name, src_reg)
        a0, a3 = rl_cache[src_name]
        print(f"[track-c] Evaluating shift '{sh}' (20 seeds x 4,096 rounds)...")
        res = evaluate_shift(sh, sup_cache[src_name], a0, a3, frozen_v2)
        shift_summaries.append({"shift": sh, "source": src_name, "oracle_floor_pct": res["oracle_floor_pct"]})
        all_rows.extend(res["rows"])
        for r in res["rows"]:
            if r["model"] in ("oracle_test_bayes_floor", "sup_source_bayes_lut", "sup_gnn_numpy", "joint_dp_proj", "r2d2_arm3_5stage", "r2d2_arm3+hybrid_ab256"):
                print(f"  [{sh:14s}] {r['model']:26s}: {r['z_ler_pct']:6.3f}% (regret={r['regret_over_oracle_pp']:+5.3f} pp, arm3-m={r['arm3_minus_model_pp']:+6.3f} pp, p={r['wilcoxon_p_arm3_vs_model']:.4g})")

    csv_p = OUT_DIR / "track_c_scoreboard.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)

    summary = {
        "schema_version": "avid-wp5-track-c-ood-v1",
        "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
        "n_test_seeds": len(TEST_SEEDS),
        "rounds_per_shift": len(TEST_SEEDS) * NUM_EPOCHS * WIN_ROUNDS,
        "total_test_rounds": 4 * len(TEST_SEEDS) * NUM_EPOCHS * WIN_ROUNDS,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "shifts": shift_summaries,
        "rows": all_rows,
    }
    json_p = OUT_DIR / "track_c_summary.json"
    json_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# WP5 Track C — OOD Distribution-Shift & Zero-Retrain Adaptation Scoreboard",
        "",
        f"- **Protocol:** [WP5_TRACK_C_PROTOCOL_AND_SIGNIFICANCE.md](WP5_TRACK_C_PROTOCOL_AND_SIGNIFICANCE.md)",
        f"- **Shared Streams:** `{len(TEST_SEEDS)}` disjoint seeds (`{TEST_SEEDS[0]}..{TEST_SEEDS[-1]}`) × `{NUM_EPOCHS}` epochs × `{WIN_ROUNDS}` rounds = **`{summary['rounds_per_shift']:,}` rounds/shift** (**`{summary['total_test_rounds']:,}` total rounds**)",
        f"- **Runtime:** `{summary['elapsed_seconds']:.1f}s` | **Boundary:** Simulation only (`d=3` code-capacity, pure-NumPy supervised counterparts + exact `sup_source_bayes_lut` ceiling).",
        "",
    ]
    for sh_meta in shift_summaries:
        sh = sh_meta["shift"]
        md.extend([
            f"## Shift: `{sh}` *(source: `{sh_meta['source']}`, oracle floor: `{sh_meta['oracle_floor_pct']:.3f}%`)*",
            "",
            "| Model | Category | Test Labels | Z-LER (%) | Regret vs Oracle (pp) | `arm3 − model` (pp, 95% CI) | Wilcoxon `p` |",
            "| :--- | :--- | :---: | ---: | ---: | :--- | ---: |",
        ])
        for r in [x for x in all_rows if x["shift"] == sh]:
            ci = f"{r['arm3_minus_model_pp']:+.3f} [{r['ci95_lo_pp']:+.3f}, {r['ci95_hi_pp']:+.3f}]"
            md.append(
                f"| `{r['model']}` | {r['category']} | {r['test_labels']} | {r['z_ler_pct']:.3f}% | {r['regret_over_oracle_pp']:+.3f} | {ci} | {r['wilcoxon_p_arm3_vs_model']:.4g} |"
            )
        md.append("")
        if sh == "abrupt_burst":
            md.extend([
                "### `abrupt_burst` Per-Phase Breakdown (Prefix `Ep 0–3` | Burst `Ep 4–11` | Recovery `Ep 12–15`)",
                "",
                "| Model | Prefix (%) | Burst (%) | Recovery (%) |",
                "| :--- | ---: | ---: | ---: |",
            ])
            for r in [x for x in all_rows if x["shift"] == sh]:
                md.append(f"| `{r['model']}` | {r['phase_prefix_pct']:.3f}% | {r['phase_burst_pct']:.3f}% | {r['phase_recovery_pct']:.3f}% |")
            md.append("")

    md_p = OUT_DIR / "WP5_TRACK_C_OOD_REPORT.md"
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")

    man = {
        "schema_version": "avid-wp5-track-c-manifest-v1",
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in (csv_p, json_p, md_p, OUT_DIR / "WP5_TRACK_C_PROTOCOL_AND_SIGNIFICANCE.md")
        },
    }
    (OUT_DIR / "sha256_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"[track-c] Done in {summary['elapsed_seconds']:.1f}s -> {OUT_DIR}")
    print(f"[track-c] summary sha256={man['files'][json_p.name]['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
