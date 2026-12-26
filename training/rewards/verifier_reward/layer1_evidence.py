"""Stage 1 — Masked robust feature normalization and shared evidence encoder (NumPy)."""
from __future__ import annotations

from typing import Optional
import numpy as np


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


class RobustFeatureNormalizer:
    """Median/IQR robust normalizer fitted STRICTLY on valid training observations."""

    def __init__(self, feature_dim: int, clip: float = 5.0) -> None:
        self.feature_dim = int(feature_dim)
        self.clip = float(clip)
        self.median = np.zeros(self.feature_dim, dtype=np.float64)
        self.iqr = np.ones(self.feature_dim, dtype=np.float64)
        self.is_fitted = False

    def fit(
        self,
        observations: np.ndarray,
        feat_mask: Optional[np.ndarray] = None,
    ) -> "RobustFeatureNormalizer":
        """Fit per-feature median and IQR on training split ONLY, ignoring masked entries."""
        obs = np.asarray(observations, dtype=np.float64)
        flat = obs.reshape(-1, self.feature_dim)
        if feat_mask is not None:
            fm = np.asarray(feat_mask, dtype=bool).reshape(-1, self.feature_dim)
        else:
            fm = np.ones_like(flat, dtype=bool)
        for j in range(self.feature_dim):
            vals = flat[fm[:, j], j]
            if vals.size == 0:
                self.median[j] = 0.0
                self.iqr[j] = 1.0
            else:
                self.median[j] = float(np.quantile(vals, 0.50))
                q75 = float(np.quantile(vals, 0.75))
                q25 = float(np.quantile(vals, 0.25))
                self.iqr[j] = float(max(q75 - q25, 1e-6))
        self.is_fitted = True
        return self

    def transform(
        self,
        x: np.ndarray,
        feat_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("RobustFeatureNormalizer must be fitted on training data before transform().")
        z = (np.asarray(x, dtype=np.float64) - self.median) / np.maximum(self.iqr, 1e-6)
        z = np.clip(z, -self.clip, self.clip)
        if feat_mask is not None:
            z = np.where(np.asarray(feat_mask, dtype=bool), z, 0.0)
        return z


class EvidenceEncoder:
    """Shared feature encoder with verifier-type embedding, GELU MLP, LayerNorm, and validity masking."""

    def __init__(
        self,
        feature_dim: int = 16,
        hidden_dim: int = 32,
        num_verifier_types: int = 5,
        type_dim: int = 8,
        seed: int = 2026,
    ) -> None:
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.type_dim = int(type_dim)
        self.normalizer = RobustFeatureNormalizer(feature_dim=self.feature_dim)
        rng = np.random.default_rng(seed)
        in_dim = self.feature_dim + self.type_dim
        self.type_emb = rng.normal(0.0, 0.15, size=(num_verifier_types, self.type_dim))
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, self.hidden_dim))
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / self.hidden_dim), size=(self.hidden_dim, self.hidden_dim))
        self.b2 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.ln_gamma = np.ones(self.hidden_dim, dtype=np.float64)
        self.ln_beta = np.zeros(self.hidden_dim, dtype=np.float64)

    def forward(
        self,
        x: np.ndarray,
        verifier_type: np.ndarray,
        node_mask: Optional[np.ndarray] = None,
        feat_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        xn = self.normalizer.transform(x, feat_mask=feat_mask)
        te = self.type_emb[np.asarray(verifier_type, dtype=np.int64)]
        comb = np.concatenate([xn, te], axis=-1)
        h = _gelu(comb @ self.w1 + self.b1)
        h = h @ self.w2 + self.b2
        h = layer_norm(h, self.ln_gamma, self.ln_beta)
        if node_mask is not None:
            h = h * np.asarray(node_mask, dtype=np.float64)[..., None]
        return h
