"""Typed Trainable Recurrent Graph Encoder (AVID V4.2 — pure NumPy with BPTT)."""

from __future__ import annotations

from typing import Dict, Tuple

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
    """Compact deterministic GRU cell with analytic step gradients for R2D2 BPTT."""

    def __init__(self, input_dim: int = 30, hidden_dim: int = 16, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        scale = 0.25
        self.Wz = rng.normal(0.0, scale, (hidden_dim, input_dim + hidden_dim))
        self.Wr = rng.normal(0.0, scale, (hidden_dim, input_dim + hidden_dim))
        self.Wh = rng.normal(0.0, scale, (hidden_dim, input_dim + hidden_dim))

    def init_hidden(self) -> np.ndarray:
        return np.zeros(self.hidden_dim, dtype=np.float64)

    def copy_from(self, other: "RecurrentGraphEncoder") -> None:
        self.Wz = other.Wz.copy()
        self.Wr = other.Wr.copy()
        self.Wh = other.Wh.copy()

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {"Wz": self.Wz.copy(), "Wr": self.Wr.copy(), "Wh": self.Wh.copy()}

    def load_state_dict(self, sd: Dict[str, np.ndarray]) -> None:
        self.Wz = np.asarray(sd["Wz"], dtype=np.float64).copy()
        self.Wr = np.asarray(sd["Wr"], dtype=np.float64).copy()
        self.Wh = np.asarray(sd["Wh"], dtype=np.float64).copy()

    def step_with_cache(self, x: np.ndarray, h_prev: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        xv = np.asarray(x, dtype=np.float64)
        xu = np.concatenate([xv, h_prev], axis=0)
        z = 1.0 / (1.0 + np.exp(-np.clip(self.Wz @ xu, -15.0, 15.0)))
        r = 1.0 / (1.0 + np.exp(-np.clip(self.Wr @ xu, -15.0, 15.0)))
        xrh = np.concatenate([xv, r * h_prev], axis=0)
        h_tilde = np.tanh(self.Wh @ xrh)
        h_next = (1.0 - z) * h_prev + z * h_tilde
        cache = {"xv": xv, "h_prev": h_prev, "xu": xu, "z": z, "r": r, "xrh": xrh, "h_tilde": h_tilde}
        return h_next, cache

    def step(self, x: np.ndarray, h_prev: np.ndarray) -> np.ndarray:
        h_next, _ = self.step_with_cache(x, h_prev)
        return h_next

    def backward_step(
        self,
        dh_next: np.ndarray,
        cache: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        z = cache["z"]
        r = cache["r"]
        h_prev = cache["h_prev"]
        h_tilde = cache["h_tilde"]
        xu = cache["xu"]
        xrh = cache["xrh"]

        dh_tilde = dh_next * z
        dz = dh_next * (h_tilde - h_prev)
        dh_prev = dh_next * (1.0 - z)

        da_h = dh_tilde * (1.0 - h_tilde * h_tilde)
        dWh = np.outer(da_h, xrh)
        dxrh = self.Wh.T @ da_h
        dh_prev += dxrh[self.input_dim :] * r
        dr = dxrh[self.input_dim :] * h_prev

        da_r = dr * r * (1.0 - r)
        dWr = np.outer(da_r, xu)
        dh_prev += (self.Wr.T @ da_r)[self.input_dim :]

        da_z = dz * z * (1.0 - z)
        dWz = np.outer(da_z, xu)
        dh_prev += (self.Wz.T @ da_z)[self.input_dim :]

        return dh_prev, {"Wz": dWz, "Wr": dWr, "Wh": dWh}
