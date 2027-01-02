"""Connectivity Validator & PhysicalLayout Contract (Layer 1 — WP 1.3)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Dict, Iterable, List, Tuple

from simulation.stimulus.hardware.topology.coupling_graph import TypedCouplingGraph


@dataclass(frozen=True)
class PhysicalLayout:
    profile_id: str
    distance: int
    ancilla_strategy: str
    data_map: Tuple[int, ...]
    x_ancilla_map: Tuple[int, ...]
    z_ancilla_map: Tuple[int, ...]
    logical_to_physical: Tuple[int, ...]
    used_edges: Tuple[Tuple[int, int], ...]
    illegal_edges: Tuple[Tuple[int, int], ...]
    mapping_cost: float
    is_valid: bool
    rejected_candidates: Tuple[Dict[str, object], ...]
    layout_hash: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "distance": self.distance,
            "ancilla_strategy": self.ancilla_strategy,
            "data_map": list(self.data_map),
            "x_ancilla_map": list(self.x_ancilla_map),
            "z_ancilla_map": list(self.z_ancilla_map),
            "logical_to_physical": list(self.logical_to_physical),
            "used_edges": [list(e) for e in self.used_edges],
            "illegal_edges": [list(e) for e in self.illegal_edges],
            "mapping_cost": self.mapping_cost,
            "is_valid": self.is_valid,
            "rejected_candidates": list(self.rejected_candidates),
            "layout_hash": self.layout_hash,
        }


def compute_layout_hash(payload: Dict[str, object]) -> str:
    canonical = {k: v for k, v in payload.items() if k != "layout_hash"}
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_required_edges(
    graph: TypedCouplingGraph,
    required_edges: Iterable[Tuple[int, int]],
    *,
    directed: bool = True,
) -> Tuple[List[Tuple[int, int]], float]:
    illegal: List[Tuple[int, int]] = []
    total_cost = 0.0
    for u, v in required_edges:
        if not graph.has_edge(u, v, directed=directed):
            illegal.append((int(u), int(v)))
        else:
            total_cost += graph.edge_cost(u, v)
    return illegal, float(total_cost)
