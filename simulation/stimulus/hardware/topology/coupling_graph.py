"""Typed Coupling Graph (Layer 1 — WP 1.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from simulation.stimulus.hardware.calibration.calibration_snapshot import CouplingEdge, HardwareCalibration


@dataclass(frozen=True)
class TypedCouplingGraph:
    n_qubits: int
    directed_edges: Tuple[CouplingEdge, ...]
    edge_lookup: Dict[Tuple[int, int], CouplingEdge]

    def has_edge(self, u: int, v: int, *, directed: bool = True) -> bool:
        if (u, v) in self.edge_lookup:
            return True
        return (not directed) and ((v, u) in self.edge_lookup)

    def edge_cost(self, u: int, v: int) -> float:
        e = self.edge_lookup.get((u, v)) or self.edge_lookup.get((v, u))
        if e is None:
            return float("inf")
        err = e.error_rate if e.error_rate is not None else 0.01
        dur_us = (e.duration_s * 1e6) if e.duration_s is not None else 0.5
        return err + 0.001 * dur_us

    def neighbors(self, u: int) -> List[int]:
        nbrs = set()
        for c, t in self.edge_lookup:
            if c == u:
                nbrs.add(t)
            elif t == u:
                nbrs.add(c)
        return sorted(nbrs)

    def to_edge_pairs(self) -> List[Tuple[int, int]]:
        return [(e.control, e.target) for e in self.directed_edges]


def build_coupling_graph(calibration: HardwareCalibration) -> TypedCouplingGraph:
    lookup: Dict[Tuple[int, int], CouplingEdge] = {}
    for e in calibration.coupling_edges:
        lookup[(e.control, e.target)] = e
    return TypedCouplingGraph(
        n_qubits=calibration.n_qubits,
        directed_edges=calibration.coupling_edges,
        edge_lookup=lookup,
    )
