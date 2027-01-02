"""Multimodal Circuit-Control-Noise-Confidence Observation Builder (AVID V4.3).

Constructs o_t = [o_syn, o_pulse, o_circuit, o_noise, o_confidence] with strict
ablation masking for:
  - 'S':   Syndrome only (o_pulse, o_circuit, o_noise, o_confidence masked to 0)
  - 'SC':  Syndrome + pulse/control + circuit context (o_noise, o_confidence masked to 0)
  - 'SCN': All 5 information groups

Never accesses hidden simulator ground-truth labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.estimation.control_feature_extractor import ControlFeatures
from avid.layer2.estimation.noise_belief import NoiseBelief
from simulation.reference.code_model.code_registry import CodeProfile

NODE_FEATURE_DIM = 9   # [pX, pY_proxy, pZ, A_i, phi_i, omega_i, tau_i, T1_norm, T2_norm]
EDGE_FEATURE_DIM = 7   # [J_ij(ZZ), K_ij(XX), L_ij(XZ), O_ij(overlap), dA_ij, dphi_ij, p_corr_ij]
SYNDROME_DIM = 6       # [mean_sX, mean_sZ, mean_dX, mean_dZ, density, delta_det]
GLOBAL_DIM = 10        # [regime_oh_proxy(3), drift, burst, cal_age, unc_s, unc_p, circuit_ver, control_valid]

VALID_ABLATION_MODES = ("S", "SC", "SCN")


@dataclass(frozen=True)
class MultimodalObservation:
    mode: str
    round_index: int
    node_features: np.ndarray      # (n_data, 9)
    edge_features: np.ndarray      # (n_edges, 7)
    syndrome_features: np.ndarray  # (6,)
    global_features: np.ndarray    # (10,)
    group_masks: Dict[str, float]


DEFAULT_OBSERVATION_MODE = "SC"


def build_multimodal_observation(
    profile: CodeProfile,
    registry: PairEdgeRegistry,
    syndrome_dict: Mapping[str, object],
    *,
    mode: str = DEFAULT_OBSERVATION_MODE,
    round_index: int = 0,
    control_features: Optional[ControlFeatures] = None,
    belief: Optional[NoiseBelief] = None,
    prev_syndrome_density: float = 0.0,
    calibration_age_norm: float = 0.1,
    circuit_version_code: float = 0.43,
    t1_norm: float = 0.8,
    t2_norm: float = 0.6,
) -> MultimodalObservation:
    if mode not in VALID_ABLATION_MODES:
        raise ValueError(f"Unsupported ablation mode {mode!r}; expected {VALID_ABLATION_MODES}")

    use_ctrl = mode in ("SC", "SCN") and control_features is not None and control_features.validity.get("telemetry_present", False)
    use_noise = mode == "SCN" and belief is not None
    use_conf = mode == "SCN" and belief is not None

    n_d = profile.n_data
    n_e = len(registry)

    # 1. o_syn: always active in S, SC, SCN
    sx_arr = np.asarray(syndrome_dict["sX"], dtype=np.float64)[:, round_index, :]
    sz_arr = np.asarray(syndrome_dict["sZ"], dtype=np.float64)[:, round_index, :]
    dx_arr = np.asarray(syndrome_dict["dX"], dtype=np.float64)[:, round_index, :]
    dz_arr = np.asarray(syndrome_dict["dZ"], dtype=np.float64)[:, round_index, :]
    mean_sx = float(sx_arr.mean())
    mean_sz = float(sz_arr.mean())
    mean_dx = float(dx_arr.mean())
    mean_dz = float(dz_arr.mean())
    density = 0.5 * (mean_dx + mean_dz)
    delta_det = density - float(prev_syndrome_density)
    syn_vec = np.array([mean_sx, mean_sz, mean_dx, mean_dz, density, delta_det], dtype=np.float64)

    # 2. Single-qubit node features X_t^(q) in R^(n_d x 9)
    nodes = np.zeros((n_d, NODE_FEATURE_DIM), dtype=np.float64)
    if use_noise:
        assert belief is not None
        px = np.asarray(belief.p_x_single, dtype=np.float64)
        pz = np.asarray(belief.p_z_single, dtype=np.float64)
        nodes[:, 0] = px * 10.0                  # scaled for neural conditioning
        nodes[:, 1] = 0.5 * (px + pz) * 5.0      # pY proxy
        nodes[:, 2] = pz * 10.0
    if use_ctrl:
        assert control_features is not None
        amp = float(control_features.delivered_cmd_ratio)
        dev = float(control_features.cmd_delivery_deviation)
        dur_us = float(control_features.mean_duration_s) * 1.0e6
        nodes[:, 3] = amp
        nodes[:, 4] = dev * 10.0                 # phase/amp distortion proxy
        nodes[:, 5] = float(control_features.zz_est_hz) / 1.0e6
        nodes[:, 6] = dur_us
        nodes[:, 7] = float(t1_norm)
        nodes[:, 8] = float(t2_norm)

    # Modulate node syn activity slightly in SC/SCN? No — keep S strictly pure syndrome in syn_vec!
    # In S mode, nodes stay 0.0 so zero control/noise/calibration information leaks into node encoder.

    # 3. Pairwise edge features X_t^(e) in R^(n_e x 7)
    edges = np.zeros((n_e, EDGE_FEATURE_DIM), dtype=np.float64)
    for eid, entry in enumerate(registry.entries):
        u, v = entry.pair
        if use_ctrl:
            assert control_features is not None
            edges[eid, 3] = float(control_features.overlap_fraction)
            edges[eid, 4] = float(control_features.cmd_delivery_deviation) * 10.0
            edges[eid, 5] = float(control_features.spectator_exposure)
        if use_noise:
            assert belief is not None
            j_zz = float(belief.p_zz_pair.get((u, v), 0.0))
            k_xx = float(belief.p_xx_pair.get((u, v), 0.0))
            l_xz = float(belief.p_xz_pair.get((u, v), 0.0))
            edges[eid, 0] = j_zz * 10.0
            edges[eid, 1] = k_xx * 10.0
            edges[eid, 2] = l_xz * 10.0
            edges[eid, 6] = (j_zz + k_xx + l_xz) * 10.0

    # 4. Global features g_t in R^(10)
    glob = np.zeros(GLOBAL_DIM, dtype=np.float64)
    if use_ctrl:
        assert control_features is not None
        glob[8] = float(circuit_version_code)
        glob[9] = 1.0
        glob[3] = float(control_features.temporal_autocorr)
        glob[4] = float(control_features.burst_activity)
    if use_noise:
        assert belief is not None
        max_pair = max(belief.p_zz_pair.values(), default=0.0)
        is_burst = float(belief.p_burst > 0.25 or density > 0.145)
        is_pair = float((not is_burst) and max_pair > 0.025)
        is_single = float((not is_burst) and (not is_pair))
        glob[0] = is_single
        glob[1] = is_pair
        glob[2] = is_burst
        glob[4] = max(glob[4], float(belief.p_burst))
    if use_conf:
        assert belief is not None
        glob[5] = float(calibration_age_norm)
        glob[6] = float(belief.uncertainty.get("std_single", 0.0)) * 5.0
        glob[7] = float(belief.uncertainty.get("std_pair", 0.0)) * 5.0

    return MultimodalObservation(
        mode=mode,
        round_index=int(round_index),
        node_features=nodes,
        edge_features=edges,
        syndrome_features=syn_vec,
        global_features=glob,
        group_masks={
            "syn": 1.0,
            "pulse": 1.0 if use_ctrl else 0.0,
            "circuit": 1.0 if use_ctrl else 0.0,
            "noise": 1.0 if use_noise else 0.0,
            "confidence": 1.0 if use_conf else 0.0,
        },
    )
