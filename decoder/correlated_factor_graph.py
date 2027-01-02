"""Correlated Factor Graph Construction for X and Z Channels (AVID V4.2)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from decoder.correlated_factor_model import PairFactorModel


@dataclass(frozen=True)
class CorrelatedFactorGraph:
    channel: str  # "X" (Z-checks detecting X errors) | "Z" (X-checks detecting Z errors)
    n_vars: int
    H: np.ndarray
    profile_hash: str
    registry_hash: str
    single_probs: np.ndarray
    pair_factors: Tuple[PairFactorModel, ...]
    var_to_checks: Tuple[Tuple[int, ...], ...]
    check_to_vars: Tuple[Tuple[int, ...], ...]
    var_to_pairs: Tuple[Tuple[int, ...], ...]
    graph_hash: str

    @classmethod
    def build(
        cls,
        *,
        channel: str,
        H: np.ndarray,
        registry: PairEdgeRegistry,
        single_probs: np.ndarray,
        pair_probs: Dict[Tuple[int, int], float],
        mechanism: str,
    ) -> "CorrelatedFactorGraph":
        if channel not in ("X", "Z"):
            raise ValueError(f"channel must be 'X' or 'Z', got {channel!r}")
        Hm = np.asarray(H, dtype=np.uint8) & 1
        m, n = Hm.shape
        if n != registry.n_data:
            raise ValueError(f"H columns ({n}) != registry n_data ({registry.n_data})")
        sp = np.asarray(single_probs, dtype=np.float64).copy()
        if sp.shape != (n,):
            raise ValueError(f"single_probs shape {sp.shape} != ({n},)")
        if not np.all(np.isfinite(sp)) or np.any((sp < 0.0) | (sp > 0.5)):
            raise ValueError("single_probs must be finite and in [0.0, 0.5]")

        v2c: List[List[int]] = [[] for _ in range(n)]
        c2v: List[List[int]] = [[] for _ in range(m)]
        for c in range(m):
            for v in np.flatnonzero(Hm[c]):
                vi = int(v)
                c2v[c].append(vi)
                v2c[vi].append(c)

        allowed = set(registry.pairs)
        pf_list: List[PairFactorModel] = []
        v2p: List[List[int]] = [[] for _ in range(n)]
        for pair, pp in sorted(pair_probs.items()):
            cp = (int(pair[0]), int(pair[1])) if int(pair[0]) < int(pair[1]) else (int(pair[1]), int(pair[0]))
            if cp not in allowed:
                raise ValueError(f"Pair {cp} not registered in PairEdgeRegistry")
            if float(pp) <= 0.0:
                continue
            fid = len(pf_list)
            pf_list.append(PairFactorModel.correlated_pair_event(cp, float(pp), mechanism=mechanism))
            v2p[cp[0]].append(fid)
            v2p[cp[1]].append(fid)

        payload = json.dumps(
            {
                "channel": channel,
                "n_vars": n,
                "H": Hm.tolist(),
                "profile_hash": registry.profile_hash,
                "registry_hash": registry.registry_hash,
                "pairs": [[list(pf.pair), pf.mechanism] for pf in pf_list],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        ghash = hashlib.sha256(payload).hexdigest()

        return cls(
            channel=channel,
            n_vars=n,
            H=Hm,
            profile_hash=registry.profile_hash,
            registry_hash=registry.registry_hash,
            single_probs=sp,
            pair_factors=tuple(pf_list),
            var_to_checks=tuple(tuple(x) for x in v2c),
            check_to_vars=tuple(tuple(x) for x in c2v),
            var_to_pairs=tuple(tuple(x) for x in v2p),
            graph_hash=ghash,
        )
