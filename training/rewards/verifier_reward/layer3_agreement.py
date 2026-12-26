"""Stage 3 — Cross-verifier reliability attention, consensus, and per-dimension disagreement gating."""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

from training.rewards.verifier_reward.layer1_evidence import layer_norm


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


class CrossVerifierAgreement:
    """Computes masked attention consensus c_t, per-dim variance d_t, scalar delta_t, and gated output z_t^(3)."""

    def __init__(self, hidden_dim: int = 32, seed: int = 2026) -> None:
        self.hidden_dim = int(hidden_dim)
        rng = np.random.default_rng(seed)
        scale = np.sqrt(1.0 / self.hidden_dim)
        self.q_vec = rng.normal(0.0, scale, size=(self.hidden_dim,))
        self.w_d = rng.normal(0.0, scale, size=(self.hidden_dim, self.hidden_dim))
        self.b_d = np.zeros(self.hidden_dim, dtype=np.float64)
        self.w_a = rng.normal(0.0, np.sqrt(1.0 / (2 * self.hidden_dim)), size=(2 * self.hidden_dim, self.hidden_dim))
        self.b_a = np.zeros(self.hidden_dim, dtype=np.float64)
        self.ln_gamma = np.ones(self.hidden_dim, dtype=np.float64)
        self.ln_beta = np.zeros(self.hidden_dim, dtype=np.float64)

    def forward(
        self,
        h: np.ndarray,
        node_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (z3 [B, H], weights [B, N], disagreement_scalar [B])."""
        scores = np.einsum("bnh,h->bn", h, self.q_vec)
        if node_mask is not None:
            mask = np.asarray(node_mask, dtype=bool)
            scores = np.where(mask, scores, -1e9)
        z = scores - np.max(scores, axis=-1, keepdims=True)
        e = np.exp(z)
        if node_mask is not None:
            e = e * np.asarray(node_mask, dtype=np.float64)
        weights = e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)  # [B, N]

        consensus = np.einsum("bn,bnh->bh", weights, h)  # [B, H]
        diff_sq = np.square(h - consensus[:, None, :])  # [B, N, H]
        disagree_vec = np.einsum("bn,bnh->bh", weights, diff_sq)  # [B, H]
        disagree_scalar = disagree_vec.sum(axis=-1)  # [B]

        gate_in = np.concatenate([consensus, disagree_vec], axis=-1)
        gate = _sigmoid(gate_in @ self.w_a + self.b_a)
        d_proj = disagree_vec @ self.w_d + self.b_d
        z3 = layer_norm(consensus + gate * d_proj, self.ln_gamma, self.ln_beta)
        return z3, weights, disagree_scalar
