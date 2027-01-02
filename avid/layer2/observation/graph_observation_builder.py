"""Typed Graph Observation Builder preserving qubit/pair/temporal identities (AVID V4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from simulation.reference.code_model.code_registry import CodeProfile
from avid.layer2.observation.control_feature_extractor import extract_control_features


@dataclass(frozen=True)
class TypedGraphObservation:
    distance: int
    round_index: int
    node_ids: Tuple[int, ...]
    node_types: Tuple[int, ...]         # 0=data, 1=x_anc, 2=z_anc
    node_features: np.ndarray           # shape (N_nodes, 6)
    edge_index: np.ndarray              # shape (2, N_edges)
    edge_types: Tuple[int, ...]         # 0=tanner_x, 1=tanner_z, 2=coupler_pair
    edge_features: np.ndarray           # shape (N_edges, 4)
    control_valid: float


def build_graph_observation(
    profile: CodeProfile,
    syndrome_dict: Dict[str, object],
    ctrl_round: Optional[Dict[str, object]],
    *,
    round_index: int,
    enable_control: bool = True,
) -> TypedGraphObservation:
    n_d, n_x, n_z = profile.n_data, profile.n_x_checks, profile.n_z_checks
    n_tot = n_d + n_x + n_z
    cf, cmask = extract_control_features(ctrl_round if enable_control else None)

    sx_r = np.asarray(syndrome_dict["sX"], dtype=float)[:, round_index, :].mean(axis=0)
    sz_r = np.asarray(syndrome_dict["sZ"], dtype=float)[:, round_index, :].mean(axis=0)
    dx_r = np.asarray(syndrome_dict["dX"], dtype=float)[:, round_index, :].mean(axis=0)
    dz_r = np.asarray(syndrome_dict["dZ"], dtype=float)[:, round_index, :].mean(axis=0)

    node_feats = np.zeros((n_tot, 6), dtype=float)
    node_types: List[int] = [0] * n_d + [1] * n_x + [2] * n_z
    for q in range(n_d):
        # Data node aggregates incident check rates + global round control context
        inc_x = [c for c, s in enumerate(profile.code.x_check_supports) if q in s]
        inc_z = [c for c, s in enumerate(profile.code.z_check_supports) if q in s]
        syn_m = 0.5 * (float(np.mean(sx_r[inc_x])) + float(np.mean(sz_r[inc_z])))
        det_m = 0.5 * (float(np.mean(dx_r[inc_x])) + float(np.mean(dz_r[inc_z])))
        node_feats[q] = [syn_m, det_m, cf[1], cf[2], cf[4], cmask]
    for c in range(n_x):
        node_feats[n_d + c] = [float(sx_r[c]), float(dx_r[c]), cf[1], cf[2], cf[4], cmask]
    for c in range(n_z):
        node_feats[n_d + n_x + c] = [float(sz_r[c]), float(dz_r[c]), cf[1], cf[2], cf[4], cmask]

    src: List[int] = []
    dst: List[int] = []
    etypes: List[int] = []
    efeats: List[List[float]] = []

    for c, supp in enumerate(profile.code.x_check_supports):
        for q in supp:
            src.append(n_d + c); dst.append(q); etypes.append(0)
            efeats.append([1.0, 0.0, cf[2], cmask])
    for c, supp in enumerate(profile.code.z_check_supports):
        for q in supp:
            src.append(n_d + n_x + c); dst.append(q); etypes.append(1)
            efeats.append([0.0, 1.0, cf[2], cmask])
    for u, v in profile.code.zz_edges:
        src.append(int(u)); dst.append(int(v)); etypes.append(2)
        efeats.append([0.0, 0.0, cf[2] * cf[4], cmask])

    return TypedGraphObservation(
        distance=profile.distance,
        round_index=round_index,
        node_ids=tuple(range(n_tot)),
        node_types=tuple(node_types),
        node_features=node_feats,
        edge_index=np.array([src, dst], dtype=np.int64),
        edge_types=tuple(etypes),
        edge_features=np.asarray(efeats, dtype=float),
        control_valid=cmask,
    )
