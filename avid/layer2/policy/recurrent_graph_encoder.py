"""Typed Recurrent Graph Encoder g_phi + f_psi (AVID V4 — Layer 2C; pure NumPy)."""

from __future__ import annotations

import numpy as np

from avid.layer2.observation.graph_observation_builder import TypedGraphObservation


def pool_typed_graph(obs: TypedGraphObservation) -> np.ndarray:
    """
    Preserve node-type and edge-type distinctions when pooling into a fixed 30-D vector:
      - 3 node types (data, x_anc, z_anc) x 6 features = 18-D
      - 3 edge types (tanner_x, tanner_z, coupler_pair) x 4 features = 12-D
    """
    parts = []
    nt_arr = np.asarray(obs.node_types)
    for nt in (0, 1, 2):
        mask = nt_arr == nt
        parts.append(obs.node_features[mask].mean(axis=0) if np.any(mask) else np.zeros(6, dtype=float))
    et_arr = np.asarray(obs.edge_types)
    for et in (0, 1, 2):
        mask = et_arr == et
        parts.append(obs.edge_features[mask].mean(axis=0) if np.any(mask) else np.zeros(4, dtype=float))
    return np.concatenate(parts, axis=0)


class RecurrentGraphEncoder:
    """Compact deterministic GRU cell h_t = f_psi(h_{t-1}, g_phi(S_t, U_t))."""

    def __init__(self, input_dim: int = 30, hidden_dim: int = 16, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        scale = 0.25
        self.Wz = rng.normal(0.0, scale, (hidden_dim, input_dim + hidden_dim))
        self.Wr = rng.normal(0.0, scale, (hidden_dim, input_dim + hidden_dim))
        self.Wh = rng.normal(0.0, scale, (hidden_dim, input_dim + hidden_dim))

    def init_hidden(self) -> np.ndarray:
        return np.zeros(self.hidden_dim, dtype=float)

    def step(self, x: np.ndarray, h_prev: np.ndarray) -> np.ndarray:
        xu = np.concatenate([np.asarray(x, dtype=float), h_prev], axis=0)
        z = 1.0 / (1.0 + np.exp(-np.clip(self.Wz @ xu, -15.0, 15.0)))
        r = 1.0 / (1.0 + np.exp(-np.clip(self.Wr @ xu, -15.0, 15.0)))
        xrh = np.concatenate([np.asarray(x, dtype=float), r * h_prev], axis=0)
        h_tilde = np.tanh(self.Wh @ xrh)
        return (1.0 - z) * h_prev + z * h_tilde
