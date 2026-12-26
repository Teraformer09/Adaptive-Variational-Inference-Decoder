"""Directed typed verifier graph topology and masked row-normalization."""
from __future__ import annotations

from typing import Optional
import numpy as np

from training.rewards.verifier_reward.schema import NUM_NODES, NUM_RELATIONS


def build_initial_verifier_graph(batch_size: int = 1) -> np.ndarray:
    """Build directed typed adjacency A with shape [B, R, N, N].

    Direction convention (matches einsum 'bij,bjh->bih'):
        A[b, r, target, source] = 1.0
    so node `target` aggregates information FROM node `source`.

    Node order:
        0 performance, 1 stability, 2 overhead, 3 generalisation, 4 regime_robustness
    Relation order:
        0 dependency, 1 consistency, 2 temporal, 3 causal_action
    """
    A = np.zeros((batch_size, NUM_RELATIONS, NUM_NODES, NUM_NODES), dtype=np.float64)

    # (source, target) tuples -> written as A[:, r, target, source] = 1.0
    edge_groups = (
        # 0: dependency
        [(0, 3), (0, 4), (1, 2), (1, 0), (4, 0), (3, 0)],
        # 1: consistency
        [(0, 3), (3, 0), (0, 4), (4, 0), (1, 2), (2, 1), (3, 4), (4, 3), (0, 1), (1, 0)],
        # 2: temporal self-loops
        [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)],
        # 3: causal_action consequences
        [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (4, 0)],
    )
    for r, edges in enumerate(edge_groups):
        for source, target in edges:
            A[:, r, target, source] = 1.0
    return A


def normalize_directed_adjacency(
    adjacency: np.ndarray,
    node_mask: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Masked row-normalization D_row^{-1} (A * mask_col + I) preserving edge direction.

    Ensures invalid/missing source nodes (node_mask[:, j] == False) NEVER send messages
    to valid target nodes.
    """
    batch, rels, nodes, _ = adjacency.shape
    a = np.asarray(adjacency, dtype=np.float64).copy()
    if node_mask is not None:
        m_col = np.asarray(node_mask, dtype=np.float64)[:, None, None, :]  # [B, 1, 1, N]
        a = a * m_col
    eye = np.eye(nodes, dtype=np.float64).reshape(1, 1, nodes, nodes)
    if node_mask is not None:
        # Keep self-loop only on valid nodes
        m_diag = np.asarray(node_mask, dtype=np.float64)[:, None, :, None]
        eye = eye * m_diag
    a = a + eye
    row_sum = np.maximum(a.sum(axis=-1, keepdims=True), eps)
    out = a / row_sum
    if node_mask is not None:
        out = out * np.asarray(node_mask, dtype=np.float64)[:, None, :, None]
    return out
