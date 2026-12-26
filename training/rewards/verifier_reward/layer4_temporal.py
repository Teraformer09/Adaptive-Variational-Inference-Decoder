"""Stage 4 — Recurrent temporal aggregation (GRUCell) and 5-regime FiLM conditioning."""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

from training.rewards.verifier_reward.layer1_evidence import layer_norm
from training.rewards.verifier_reward.layer3_agreement import _sigmoid


class TemporalRegimeAggregator:
    """Maintains causal GRU memory over epochs and applies 5-regime FiLM modulation."""

    def __init__(self, hidden_dim: int = 32, regime_dim: int = 5, seed: int = 2026) -> None:
        self.hidden_dim = int(hidden_dim)
        self.regime_dim = int(regime_dim)
        rng = np.random.default_rng(seed)
        s = np.sqrt(1.0 / (2 * self.hidden_dim))
        self.w_z = rng.normal(0.0, s, size=(2 * self.hidden_dim, self.hidden_dim))
        self.b_z = np.zeros(self.hidden_dim, dtype=np.float64)
        self.w_r = rng.normal(0.0, s, size=(2 * self.hidden_dim, self.hidden_dim))
        self.b_r = np.zeros(self.hidden_dim, dtype=np.float64)
        self.w_h = rng.normal(0.0, s, size=(2 * self.hidden_dim, self.hidden_dim))
        self.b_h = np.zeros(self.hidden_dim, dtype=np.float64)

        self.w_m = rng.normal(0.0, np.sqrt(1.0 / self.regime_dim), size=(self.regime_dim, self.hidden_dim))
        self.w_film = rng.normal(0.0, 0.05, size=(self.hidden_dim, 2 * self.hidden_dim))
        self.b_film = np.zeros(2 * self.hidden_dim, dtype=np.float64)
        self.ln_gamma = np.ones(self.hidden_dim, dtype=np.float64)
        self.ln_beta = np.zeros(self.hidden_dim, dtype=np.float64)

    def init_state(self, batch_size: int = 1) -> np.ndarray:
        return np.zeros((batch_size, self.hidden_dim), dtype=np.float64)

    def forward(
        self,
        z3: np.ndarray,
        regime_vec: np.ndarray,
        mem_prev: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (z4 [B, H], mem_next [B, H])."""
        bsz = z3.shape[0]
        h_prev = self.init_state(bsz) if mem_prev is None else np.asarray(mem_prev, dtype=np.float64)
        xh = np.concatenate([z3, h_prev], axis=-1)
        upd_g = _sigmoid(xh @ self.w_z + self.b_z)
        rst_g = _sigmoid(xh @ self.w_r + self.b_r)
        cand_in = np.concatenate([z3, rst_g * h_prev], axis=-1)
        cand = np.tanh(cand_in @ self.w_h + self.b_h)
        mem_next = (1.0 - upd_g) * h_prev + upd_g * cand

        e_m = np.asarray(regime_vec, dtype=np.float64) @ self.w_m
        film = e_m @ self.w_film + self.b_film
        gamma_m = film[..., : self.hidden_dim]
        beta_m = film[..., self.hidden_dim :]
        z4 = layer_norm((1.0 + gamma_m) * mem_next + beta_m, self.ln_gamma, self.ln_beta)
        return z4, mem_next
