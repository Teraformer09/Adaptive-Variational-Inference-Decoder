"""Canonical Topology-Validated Pair-Edge Registry (AVID V4.2).

Extracts canonical sorted edges (min(i,j), max(i,j)) from a validated CodeProfile
(never hardcoding d=3's 12 edges onto d=5), assigns stable IDs, records supported
correlated mechanisms, and computes a deterministic registry SHA-256 hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from simulation.reference.code_model.code_registry import CodeProfile

DEFAULT_MECHANISMS: Tuple[str, ...] = ("ZZ", "XX", "XZ")


@dataclass(frozen=True)
class PairEdgeEntry:
    edge_id: int
    pair: Tuple[int, int]
    mechanisms: Tuple[str, ...]
    metadata: Dict[str, object]


class PairEdgeRegistry:
    def __init__(
        self,
        *,
        distance: int,
        n_data: int,
        profile_hash: str,
        edges: Iterable[Tuple[int, int]],
        mechanisms: Tuple[str, ...] = DEFAULT_MECHANISMS,
    ) -> None:
        self.distance = int(distance)
        self.n_data = int(n_data)
        self.profile_hash = str(profile_hash)
        canon: List[Tuple[int, int]] = []
        seen = set()
        for raw in edges:
            if len(raw) != 2:
                raise ValueError(f"Edge {raw!r} must have length 2")
            u, v = int(raw[0]), int(raw[1])
            if u == v:
                raise ValueError(f"Self-edge ({u}, {v}) rejected")
            if u < 0 or v < 0 or u >= self.n_data or v >= self.n_data:
                raise ValueError(f"Edge ({u}, {v}) out of range for n_data={self.n_data}")
            cp = (u, v) if u < v else (v, u)
            if cp in seen:
                raise ValueError(f"Duplicate canonical edge {cp} rejected")
            seen.add(cp)
            canon.append(cp)

        canon.sort()
        self.entries: Tuple[PairEdgeEntry, ...] = tuple(
            PairEdgeEntry(
                edge_id=idx,
                pair=pair,
                mechanisms=tuple(mechanisms),
                metadata={"manhattan_distance_kind": "code_connectivity"},
            )
            for idx, pair in enumerate(canon)
        )
        self._pair_to_id: Dict[Tuple[int, int], int] = {e.pair: e.edge_id for e in self.entries}
        self._id_to_pair: Dict[int, Tuple[int, int]] = {e.edge_id: e.pair for e in self.entries}
        self.registry_hash: str = self._compute_hash()

    def _compute_hash(self) -> str:
        payload = json.dumps(
            {
                "distance": self.distance,
                "n_data": self.n_data,
                "profile_hash": self.profile_hash,
                "edges": [[e.edge_id, e.pair[0], e.pair[1], list(e.mechanisms)] for e in self.entries],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_code_profile(
        cls,
        profile: CodeProfile,
        *,
        extra_edges: Optional[Iterable[Tuple[int, int]]] = None,
        mechanisms: Tuple[str, ...] = DEFAULT_MECHANISMS,
    ) -> "PairEdgeRegistry":
        edge_set = set()
        for u, v in profile.code.zz_edges:
            a, b = int(u), int(v)
            if a == b:
                raise ValueError(f"Self-edge ({a}, {b}) in code profile")
            edge_set.add((a, b) if a < b else (b, a))
        if extra_edges:
            for u, v in extra_edges:
                a, b = int(u), int(v)
                if a == b:
                    raise ValueError(f"Self-edge ({a}, {b}) in extra_edges")
                edge_set.add((a, b) if a < b else (b, a))
        return cls(
            distance=profile.distance,
            n_data=profile.n_data,
            profile_hash=profile.profile_hash,
            edges=sorted(edge_set),
            mechanisms=mechanisms,
        )

    @property
    def pairs(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(e.pair for e in self.entries)

    def pair_to_id(self, u: int, v: int) -> int:
        cp = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
        if cp not in self._pair_to_id:
            raise KeyError(f"Pair {cp} not registered for d={self.distance}")
        return self._pair_to_id[cp]

    def id_to_pair(self, edge_id: int) -> Tuple[int, int]:
        if int(edge_id) not in self._id_to_pair:
            raise KeyError(f"edge_id {edge_id} not registered for d={self.distance}")
        return self._id_to_pair[int(edge_id)]

    def __len__(self) -> int:
        return len(self.entries)

    def contains(self, u: int, v: int) -> bool:
        cp = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
        return cp in self._pair_to_id
