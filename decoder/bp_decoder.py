"""Normalized Min-Sum Belief Propagation Decoder with V4.2 Correlated-BP Dispatch."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import StructuredDecoderWeights
from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from decoder.correlated_bp_decoder import decode_correlated_bp
from decoder.correlated_factor_graph import CorrelatedFactorGraph
from decoder.decoder_weight_interface import q7_8_to_float_llr


def decode_min_sum_bp(
    H: np.ndarray,
    syndrome: np.ndarray,
    prior_q7_8: np.ndarray,
    *,
    max_iter: int = 5,
    alpha: float = 0.75,
) -> tuple[np.ndarray, bool]:
    Hm = np.asarray(H, dtype=np.uint8)
    s = np.asarray(syndrome, dtype=np.uint8)
    m, n = Hm.shape
    llr_init = q7_8_to_float_llr(prior_q7_8)

    if not np.any(s):
        return np.zeros(n, dtype=np.uint8), True

    v2c = np.zeros((m, n), dtype=float)
    c2v = np.zeros((m, n), dtype=float)
    for c in range(m):
        nbrs = np.flatnonzero(Hm[c])
        v2c[c, nbrs] = llr_init[nbrs]

    est = np.zeros(n, dtype=np.uint8)
    for _ in range(max_iter):
        for c in range(m):
            nbrs = np.flatnonzero(Hm[c])
            parity_sign = -1.0 if s[c] == 1 else 1.0
            for v in nbrs:
                others = [u for u in nbrs if u != v]
                prod_s = parity_sign
                min_m = float("inf")
                for u in others:
                    val = v2c[c, u]
                    if val < 0.0:
                        prod_s = -prod_s
                    av = abs(val)
                    if av < min_m:
                        min_m = av
                c2v[c, v] = alpha * prod_s * min_m

        post = llr_init + c2v.sum(axis=0)
        est = (post < 0.0).astype(np.uint8)
        if np.array_equal((Hm @ est) % 2, s):
            return est, True

        for c in range(m):
            nbrs = np.flatnonzero(Hm[c])
            for v in nbrs:
                v2c[c, v] = post[v] - c2v[c, v]

    return est, bool(np.array_equal((Hm @ est) % 2, s))


def decode_bp(
    H: np.ndarray,
    syndrome: np.ndarray,
    weights: StructuredDecoderWeights,
    *,
    channel: str = "Z",
    decoder_mode: str = "standard_bp",
    registry: Optional[PairEdgeRegistry] = None,
    max_iter: int = 8,
    alpha: float = 0.75,
) -> Dict[str, object]:
    """Unified V4.2 BP dispatch preserving standard_bp as baseline and correlated_bp as selectable mode."""
    if decoder_mode not in ("standard_bp", "correlated_bp"):
        raise ValueError(f"Unsupported decoder_mode {decoder_mode!r}")
    if not isinstance(weights, StructuredDecoderWeights):
        raise TypeError("weights must be StructuredDecoderWeights")
    if channel not in ("X", "Z"):
        raise ValueError(f"channel must be 'X' or 'Z', got {channel!r}")

    if decoder_mode == "standard_bp":
        prior_q = weights.x_llr_q7_8 if channel == "X" else weights.z_llr_q7_8
        est, conv = decode_min_sum_bp(H, syndrome, prior_q, max_iter=max_iter, alpha=alpha)
        s = np.asarray(syndrome, dtype=np.uint8) & 1
        return {
            "estimate": est,
            "converged": conv,
            "iterations": max_iter if not conv else 1,
            "residual_weight": int(np.sum(((np.asarray(H, dtype=np.uint8) @ est) % 2) ^ s)),
            "decoder_mode": "standard_bp",
            "weight_checksum": weights.checksum,
            "profile_hash": weights.profile_hash,
            "numerical_ok": True,
        }

    if registry is None:
        raise ValueError("registry is required for decoder_mode='correlated_bp'")
    if registry.profile_hash != weights.profile_hash:
        raise ValueError("registry.profile_hash does not match weights.profile_hash")
    single_p = weights.x_probs if channel == "X" else weights.z_probs
    pair_p = weights.pair_xx_probs if channel == "X" else weights.pair_zz_probs
    mech = "XX" if channel == "X" else "ZZ"
    cfg = CorrelatedFactorGraph.build(
        channel=channel,
        H=H,
        registry=registry,
        single_probs=single_p,
        pair_probs=pair_p,
        mechanism=mech,
    )
    res = decode_correlated_bp(cfg, syndrome, max_iter=max_iter, alpha=alpha)
    res["weight_checksum"] = weights.checksum
    res["profile_hash"] = weights.profile_hash
    return res
