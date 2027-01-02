"""
Typed Graph-Aware Normalizer (AVID V4 — Layer 2A).

Normalizes node features SEPARATELY by node type (`data`, `x_anc`, `z_anc`)
and edge features SEPARATELY by edge type (`tanner_x`, `tanner_z`, `coupler_pair`),
using train-only fitted statistics and masking missing control flags strictly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from avid.layer2.observation.graph_observation_builder import TypedGraphObservation


@dataclass
class _TypeStats:
    mean: np.ndarray
    std: np.ndarray


class TypedGraphNormalizer:
    def __init__(self, eps: float = 1.0e-6) -> None:
        self.eps = eps
        self._node_stats: Dict[int, _TypeStats] = {}
        self._edge_stats: Dict[int, _TypeStats] = {}
        self._fitted = False

    def fit(self, observations: Sequence[TypedGraphObservation]) -> "TypedGraphNormalizer":
        if not observations:
            raise ValueError("Cannot fit TypedGraphNormalizer on empty observation list")
        for nt in (0, 1, 2):
            rows = []
            for obs in observations:
                mask = np.asarray(obs.node_types) == nt
                if np.any(mask):
                    rows.append(obs.node_features[mask])
            if rows:
                mat = np.concatenate(rows, axis=0)
                self._node_stats[nt] = _TypeStats(mean=mat.mean(axis=0), std=np.maximum(mat.std(axis=0), self.eps))
        for et in (0, 1, 2):
            rows = []
            for obs in observations:
                mask = np.asarray(obs.edge_types) == et
                if np.any(mask):
                    rows.append(obs.edge_features[mask])
            if rows:
                mat = np.concatenate(rows, axis=0)
                self._edge_stats[et] = _TypeStats(mean=mat.mean(axis=0), std=np.maximum(mat.std(axis=0), self.eps))
        self._fitted = True
        return self

    def transform(self, obs: TypedGraphObservation) -> TypedGraphObservation:
        if not self._fitted:
            raise RuntimeError("TypedGraphNormalizer must be fitted on training data before transform()")
        nf = obs.node_features.copy()
        nt_arr = np.asarray(obs.node_types)
        for nt, st in self._node_stats.items():
            mask = nt_arr == nt
            if np.any(mask):
                # Never distort validity mask column (last column)
                scaled = (nf[mask] - st.mean) / st.std
                scaled[:, -1] = nf[mask, -1]
                nf[mask] = scaled

        ef = obs.edge_features.copy()
        et_arr = np.asarray(obs.edge_types)
        for et, st in self._edge_stats.items():
            mask = et_arr == et
            if np.any(mask):
                scaled = (ef[mask] - st.mean) / st.std
                scaled[:, -1] = ef[mask, -1]
                ef[mask] = scaled

        return TypedGraphObservation(
            distance=obs.distance,
            round_index=obs.round_index,
            node_ids=obs.node_ids,
            node_types=obs.node_types,
            node_features=nf,
            edge_index=obs.edge_index,
            edge_types=obs.edge_types,
            edge_features=ef,
            control_valid=obs.control_valid,
        )
