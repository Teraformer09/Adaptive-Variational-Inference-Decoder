"""Log-Domain Correlated-Factor Belief Propagation Decoder (AVID V4.2).

Uses explicit binary pair factors psi(e_u, e_v) over {00, 01, 10, 11} alongside
single-qubit priors and parity-check factors. Reduces cleanly to standard BP
when pair_factors is empty.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from decoder.correlated_factor_graph import CorrelatedFactorGraph


def _pair_factor_to_var_llr(log_psi: np.ndarray, other_llr: float, target_is_first: bool) -> float:
    """Exact log-domain sum-product message from binary pair factor to one endpoint.

    Given incoming message L_other = log(P(e_other=0) / P(e_other=1)), computes:
      m(e_t=0) = log(exp(log_psi[00] + a0) + exp(log_psi[01] + a1))
      m(e_t=1) = log(exp(log_psi[10] + a0) + exp(log_psi[11] + a1))
    and returns m(0) - m(1).
    """
    # Normalize other message into log p(0)=0, log p(1)=-L_other
    a0 = 0.0
    a1 = float(np.clip(-other_llr, -40.0, 40.0))
    if target_is_first:
        # indices: (0,0)->0, (0,1)->1, (1,0)->2, (1,1)->3
        l0 = float(np.logaddexp(log_psi[0] + a0, log_psi[1] + a1))
        l1 = float(np.logaddexp(log_psi[2] + a0, log_psi[3] + a1))
    else:
        # target is second: (0,0)->0, (1,0)->2 | (0,1)->1, (1,1)->3
        l0 = float(np.logaddexp(log_psi[0] + a0, log_psi[2] + a1))
        l1 = float(np.logaddexp(log_psi[1] + a0, log_psi[3] + a1))
    return float(np.clip(l0 - l1, -30.0, 30.0))


def decode_correlated_bp(
    graph: CorrelatedFactorGraph,
    syndrome: np.ndarray,
    *,
    max_iter: int = 12,
    alpha: float = 0.75,
    damping: float = 0.2,
) -> Dict[str, object]:
    s = np.asarray(syndrome, dtype=np.uint8) & 1
    m, n = graph.H.shape
    if s.shape != (m,):
        raise ValueError(f"Syndrome shape {s.shape} != ({m},)")

    sp = np.clip(graph.single_probs, 1.0e-5, 0.5 - 1.0e-7)
    llr_single = np.log((1.0 - sp) / sp)
    if not np.any(s):
        return {
            "estimate": np.zeros(n, dtype=np.uint8),
            "converged": True,
            "iterations": 0,
            "residual_weight": 0,
            "decoder_mode": "correlated_bp",
            "graph_hash": graph.graph_hash,
            "numerical_ok": True,
        }

    # Check <-> var messages
    v2c = np.zeros((m, n), dtype=np.float64)
    c2v = np.zeros((m, n), dtype=np.float64)
    for c in range(m):
        for v in graph.check_to_vars[c]:
            v2c[c, v] = llr_single[v]

    # Pair factor <-> var messages
    n_pairs = len(graph.pair_factors)
    p_log = [pf.log_probs(eps=1.0e-12) for pf in graph.pair_factors]
    # Note: convert pure (1,1) pair factor into soft correlated coupling around 00/11
    # so zero-probability entries remain finite in log-domain and allow single-qubit flips
    # only via the variable's own single-qubit prior (via sum-product with XOR-pair!).
    p_log_xor = []
    for pf in graph.pair_factors:
        pp = float(np.clip(pf.probs[3], 1.0e-6, 0.49))
        # Factor over (e_u, e_v) favoring equality e_u == e_v with strength (1-pp) vs pp
        # Wait: for correlated (1,1) fault x with P(x=1)=pp, if x=1 flips BOTH u and v,
        # observing u=1 provides strong evidence for v=1! Use symmetric XOR-correlated table
        # normalized over (00, 01, 10, 11).
        arr = np.array([1.0 - pp, 0.5 * (1.0 - pp), 0.5 * (1.0 - pp), pp + 0.5 * (1.0 - pp)], dtype=np.float64)
        # Better exact formulation: coupling factor phi(u,v) = 1 if u==v==0, pp if u==v==1, small eps otherwise
        # Derive exact joint with single priors: P(e_u, e_v) from composed_without_double_counting
        u, v = pf.pair
        pu, pv = float(sp[u]), float(sp[v])
        ind = np.array([(1.0 - pu) * (1.0 - pv), (1.0 - pu) * pv, pu * (1.0 - pv), pu * pv], dtype=np.float64)
        swapped = ind[[3, 2, 1, 0]]
        joint = (1.0 - pp) * ind + pp * swapped
        # Divide out single-qubit marginals ind so the pair factor adds PURE correlation (no double counting!)
        ratio = np.maximum(joint, 1.0e-12) / np.maximum(ind, 1.0e-12)
        p_log_xor.append(np.log(ratio))

    v2p = np.zeros((n_pairs, 2), dtype=np.float64)
    p2v = np.zeros((n_pairs, 2), dtype=np.float64)
    for fid, pf in enumerate(graph.pair_factors):
        v2p[fid, 0] = llr_single[pf.pair[0]]
        v2p[fid, 1] = llr_single[pf.pair[1]]

    est = np.zeros(n, dtype=np.uint8)
    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        # 1. Check-to-variable (normalized min-sum)
        new_c2v = np.zeros_like(c2v)
        for c in range(m):
            nbrs = graph.check_to_vars[c]
            parity_sign = -1.0 if s[c] == 1 else 1.0
            for v in nbrs:
                prod_s = parity_sign
                min_m = float("inf")
                for u in nbrs:
                    if u == v:
                        continue
                    val = v2c[c, u]
                    if val < 0.0:
                        prod_s = -prod_s
                    av = abs(val)
                    if av < min_m:
                        min_m = av
                new_c2v[c, v] = alpha * prod_s * (0.0 if min_m == float("inf") else min_m)
        c2v = (1.0 - damping) * new_c2v + damping * c2v

        # 2. Pair-factor-to-variable (exact log-domain sum-product)
        new_p2v = np.zeros_like(p2v)
        for fid in range(n_pairs):
            lp = p_log_xor[fid]
            new_p2v[fid, 0] = _pair_factor_to_var_llr(lp, v2p[fid, 1], target_is_first=True)
            new_p2v[fid, 1] = _pair_factor_to_var_llr(lp, v2p[fid, 0], target_is_first=False)
        p2v = (1.0 - damping) * new_p2v + damping * p2v

        # 3. Variable marginals & decision
        pair_sum = np.zeros(n, dtype=np.float64)
        for fid, pf in enumerate(graph.pair_factors):
            pair_sum[pf.pair[0]] += p2v[fid, 0]
            pair_sum[pf.pair[1]] += p2v[fid, 1]
        post = llr_single + c2v.sum(axis=0) + pair_sum
        if not np.all(np.isfinite(post)):
            return {
                "estimate": np.zeros(n, dtype=np.uint8),
                "converged": False,
                "iterations": iters,
                "residual_weight": int(np.sum(s)),
                "decoder_mode": "correlated_bp",
                "graph_hash": graph.graph_hash,
                "numerical_ok": False,
            }

        est = (post < 0.0).astype(np.uint8)
        if np.array_equal((graph.H @ est) % 2, s):
            converged = True
            break

        # 4. Variable-to-check & variable-to-pair extrinsic updates
        for c in range(m):
            for v in graph.check_to_vars[c]:
                v2c[c, v] = float(np.clip(post[v] - c2v[c, v], -30.0, 30.0))
        for fid, pf in enumerate(graph.pair_factors):
            v2p[fid, 0] = float(np.clip(post[pf.pair[0]] - p2v[fid, 0], -30.0, 30.0))
            v2p[fid, 1] = float(np.clip(post[pf.pair[1]] - p2v[fid, 1], -30.0, 30.0))

    residual = int(np.sum(((graph.H @ est) % 2) ^ s))
    return {
        "estimate": est,
        "converged": converged,
        "iterations": iters,
        "residual_weight": residual,
        "decoder_mode": "correlated_bp",
        "graph_hash": graph.graph_hash,
        "numerical_ok": True,
    }
