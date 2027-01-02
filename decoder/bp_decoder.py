"""Normalized Min-Sum Belief Propagation Decoder (alpha=0.75, works for d=3 & d=5)."""

from __future__ import annotations

import numpy as np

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
