"""Candidate Layout Optimizer & Scorer (Layer 1 — WP 1.3)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from simulation.stimulus.hardware.topology.connectivity_validator import validate_required_edges
from simulation.stimulus.hardware.topology.coupling_graph import TypedCouplingGraph


def score_candidate_layout(
    graph: TypedCouplingGraph,
    logical_to_physical: Sequence[int],
    logical_edges: Sequence[Tuple[int, int]],
    *,
    directed: bool = True,
) -> Tuple[bool, float, List[Tuple[int, int]], List[Tuple[int, int]]]:
    phys_edges = [(int(logical_to_physical[u]), int(logical_to_physical[v])) for u, v in logical_edges]
    illegal, cost = validate_required_edges(graph, phys_edges, directed=directed)
    return len(illegal) == 0, cost, phys_edges, illegal
