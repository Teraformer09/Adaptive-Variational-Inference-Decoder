"""
Qubit Layout Mapper (Layer 1 — WP 1.3).

Maps logical data and ancilla qubits onto physical qubits with an explicit
ancilla resource model (`one_per_check`: 17 qubits for d=3, 49 qubits for d=5;
`reused_basis`: 13 qubits for d=3, 37 qubits for d=5). Records rejected
candidates and refuses to silently hide infeasible connectivity.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from simulation.reference.code_model.code_registry import CodeProfile
from simulation.stimulus.hardware.circuits.stabilizer_registry import StabilizerRegistry
from simulation.stimulus.hardware.topology.connectivity_validator import (
    PhysicalLayout,
    compute_layout_hash,
)
from simulation.stimulus.hardware.topology.coupling_graph import TypedCouplingGraph
from simulation.stimulus.hardware.topology.layout_optimizer import score_candidate_layout


def map_code_to_topology(
    profile: CodeProfile,
    graph: TypedCouplingGraph,
    *,
    ancilla_strategy: str = "one_per_check",
    candidate_layouts: Optional[Sequence[Sequence[int]]] = None,
    directed: bool = True,
) -> PhysicalLayout:
    registry = StabilizerRegistry(profile)
    n_data = profile.n_data
    n_x = profile.n_x_checks
    n_z = profile.n_z_checks
    if ancilla_strategy == "one_per_check":
        n_total = n_data + n_x + n_z
        x_anc_logical = list(range(n_data, n_data + n_x))
        z_anc_logical = list(range(n_data + n_x, n_total))
    elif ancilla_strategy == "reused_basis":
        n_shared = max(n_x, n_z)
        n_total = n_data + n_shared
        x_anc_logical = list(range(n_data, n_data + n_x))
        z_anc_logical = list(range(n_data, n_data + n_z))
    else:
        raise ValueError(f"Unsupported ancilla_strategy '{ancilla_strategy}'")

    logical_edges = registry.all_entangling_pairs(x_anc_logical, z_anc_logical)
    if candidate_layouts is None:
        if graph.n_qubits < n_total:
            raise ValueError(
                f"Backend has {graph.n_qubits} physical qubits, fewer than required {n_total} "
                f"for {profile.profile_id} ({ancilla_strategy})"
            )
        candidates = [tuple(range(n_total))]
    else:
        candidates = [tuple(int(q) for q in cand) for cand in candidate_layouts]

    best: Optional[Tuple[float, Tuple[int, ...], List[Tuple[int, int]], List[Tuple[int, int]]]] = None
    rejected: List[Dict[str, object]] = []

    for idx, cand in enumerate(candidates):
        if len(cand) != n_total or len(set(cand)) != n_total or any(q < 0 or q >= graph.n_qubits for q in cand):
            rejected.append({"candidate_index": idx, "reason": "invalid_length_duplicate_or_oob"})
            continue
        ok, cost, phys_edges, illegal = score_candidate_layout(graph, cand, logical_edges, directed=directed)
        if not ok:
            rejected.append(
                {
                    "candidate_index": idx,
                    "reason": "illegal_entangling_edges",
                    "illegal_edges": [list(e) for e in illegal],
                }
            )
            continue
        if best is None or cost < best[0]:
            best = (cost, cand, phys_edges, illegal)

    if best is None:
        # Return an explicit invalid layout object rather than hiding infeasibility
        fallback_cand = candidates[0] if candidates else ()
        fallback_illegal = (
            score_candidate_layout(graph, fallback_cand, logical_edges, directed=directed)[3]
            if len(fallback_cand) == n_total
            else []
        )
        payload = {
            "profile_id": profile.profile_id,
            "distance": profile.distance,
            "ancilla_strategy": ancilla_strategy,
            "data_map": [],
            "x_ancilla_map": [],
            "z_ancilla_map": [],
            "logical_to_physical": [],
            "used_edges": [],
            "illegal_edges": [list(e) for e in fallback_illegal],
            "mapping_cost": float("inf"),
            "is_valid": False,
            "rejected_candidates": rejected,
        }
        return PhysicalLayout(
            profile_id=profile.profile_id,
            distance=profile.distance,
            ancilla_strategy=ancilla_strategy,
            data_map=(),
            x_ancilla_map=(),
            z_ancilla_map=(),
            logical_to_physical=(),
            used_edges=(),
            illegal_edges=tuple(fallback_illegal),
            mapping_cost=float("inf"),
            is_valid=False,
            rejected_candidates=tuple(rejected),
            layout_hash=compute_layout_hash(payload),
        )

    cost, chosen, phys_edges, illegal = best
    data_map = chosen[:n_data]
    x_anc_map = tuple(chosen[i] for i in x_anc_logical)
    z_anc_map = tuple(chosen[i] for i in z_anc_logical)
    payload = {
        "profile_id": profile.profile_id,
        "distance": profile.distance,
        "ancilla_strategy": ancilla_strategy,
        "data_map": list(data_map),
        "x_ancilla_map": list(x_anc_map),
        "z_ancilla_map": list(z_anc_map),
        "logical_to_physical": list(chosen),
        "used_edges": [list(e) for e in phys_edges],
        "illegal_edges": [list(e) for e in illegal],
        "mapping_cost": cost,
        "is_valid": True,
        "rejected_candidates": rejected,
    }
    return PhysicalLayout(
        profile_id=profile.profile_id,
        distance=profile.distance,
        ancilla_strategy=ancilla_strategy,
        data_map=data_map,
        x_ancilla_map=x_anc_map,
        z_ancilla_map=z_anc_map,
        logical_to_physical=chosen,
        used_edges=tuple(phys_edges),
        illegal_edges=tuple(illegal),
        mapping_cost=cost,
        is_valid=True,
        rejected_candidates=tuple(rejected),
        layout_hash=compute_layout_hash(payload),
    )
