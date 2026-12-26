"""Stage 2 — Pre-masked, directed, relation-gated typed verifier message passing (NumPy)."""
from __future__ import annotations

from typing import Optional
import numpy as np

from training.rewards.verifier_reward.graph_topology import normalize_directed_adjacency
from training.rewards.verifier_reward.layer1_evidence import _gelu, layer_norm


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-12)


class TypedMessagePassingBlock:
    """Single directed typed message-passing block with pre-aggregation node masking."""

    def __init__(self, hidden_dim: int = 32, num_relations: int = 4, seed: int = 2026) -> None:
        self.hidden_dim = int(hidden_dim)
        self.num_relations = int(num_relations)
        rng = np.random.default_rng(seed)
        scale = np.sqrt(1.0 / self.hidden_dim)
        self.w_rel = [
            rng.normal(0.0, scale, size=(self.hidden_dim, self.hidden_dim))
            for _ in range(self.num_relations)
        ]
        self.w_gate = rng.normal(0.0, scale, size=(self.hidden_dim, self.num_relations))
        self.b_gate = np.zeros(self.num_relations, dtype=np.float64)
        self.w_out = rng.normal(0.0, scale, size=(self.hidden_dim, self.hidden_dim))
        self.b_out = np.zeros(self.hidden_dim, dtype=np.float64)
        self.ln_gamma = np.ones(self.hidden_dim, dtype=np.float64)
        self.ln_beta = np.zeros(self.hidden_dim, dtype=np.float64)

    def forward(
        self,
        h: np.ndarray,
        adjacency: np.ndarray,
        node_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """h: [B, N, H], adjacency: [B, R, N, N] (row=target, col=source), node_mask: [B, N]."""
        h_in = np.asarray(h, dtype=np.float64)
        if node_mask is not None:
            m = np.asarray(node_mask, dtype=np.float64)[..., None]
            # Mask BEFORE aggregation so invalid nodes cannot leak into neighbors
            h_masked = h_in * m
        else:
            m = None
            h_masked = h_in

        a = normalize_directed_adjacency(adjacency, node_mask=node_mask)
        rel_msgs = []
        for r in range(self.num_relations):
            proj = h_masked @ self.w_rel[r]
            msg = np.einsum("bij,bjh->bih", a[:, r], proj)
            rel_msgs.append(msg)
        msgs = np.stack(rel_msgs, axis=2)  # [B, N, R, H]
        gates = _softmax(h_masked @ self.w_gate + self.b_gate, axis=-1)  # [B, N, R]
        combined = (msgs * gates[..., None]).sum(axis=2)  # [B, N, H]
        upd = _gelu(combined @ self.w_out + self.b_out)
        out = layer_norm(h_masked + upd, self.ln_gamma, self.ln_beta)
        if m is not None:
            out = out * m
        return out


class TypedVerifierGraphEncoder:
    """Stack of `num_blocks` (default 2, avoiding oversmoothing) typed message-passing blocks."""

    def __init__(
        self,
        hidden_dim: int = 32,
        num_relations: int = 4,
        num_blocks: int = 2,
        seed: int = 2026,
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.blocks = [
            TypedMessagePassingBlock(hidden_dim=hidden_dim, num_relations=num_relations, seed=seed + 17 * idx)
            for idx in range(self.num_blocks)
        ]

    def forward(
        self,
        h: np.ndarray,
        adjacency: np.ndarray,
        node_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        cur = h
        for blk in self.blocks:
            cur = blk.forward(cur, adjacency, node_mask=node_mask)
        return cur
