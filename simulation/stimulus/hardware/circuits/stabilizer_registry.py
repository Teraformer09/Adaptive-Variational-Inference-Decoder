"""
Stabilizer Registry (Layer 1 — WP 1.4 required addition).

Produces canonical ordered X- and Z-stabilizer descriptors strictly from a
validated `CodeProfile`, keeping check ordering deterministic across circuits,
syndrome reconstruction, and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from simulation.reference.code_model.code_registry import CodeProfile


@dataclass(frozen=True)
class StabilizerSpec:
    basis: str                    # "X" or "Z"
    check_index: int              # 0..n_checks-1 within basis
    data_support: Tuple[int, ...]
    weight: int
    coord: Tuple[float, float]


class StabilizerRegistry:
    """Canonical stabilizer ordering derived from a CodeProfile."""

    def __init__(self, profile: CodeProfile) -> None:
        self.profile = profile
        self.x_stabilizers: Tuple[StabilizerSpec, ...] = tuple(
            StabilizerSpec(
                basis="X",
                check_index=i,
                data_support=tuple(supp),
                weight=len(supp),
                coord=tuple(profile.code.x_check_coords[i]),
            )
            for i, supp in enumerate(profile.code.x_check_supports)
        )
        self.z_stabilizers: Tuple[StabilizerSpec, ...] = tuple(
            StabilizerSpec(
                basis="Z",
                check_index=i,
                data_support=tuple(supp),
                weight=len(supp),
                coord=tuple(profile.code.z_check_coords[i]),
            )
            for i, supp in enumerate(profile.code.z_check_supports)
        )

    @property
    def n_x(self) -> int:
        return len(self.x_stabilizers)

    @property
    def n_z(self) -> int:
        return len(self.z_stabilizers)

    def all_entangling_pairs(self, ancilla_map_x: List[int], ancilla_map_z: List[int]) -> List[Tuple[int, int]]:
        """Return all undirected logical (data_qubit, ancilla_qubit) interactions needed."""
        pairs: List[Tuple[int, int]] = []
        for stab in self.x_stabilizers:
            anc = ancilla_map_x[stab.check_index]
            for dq in stab.data_support:
                pairs.append((anc, dq))
        for stab in self.z_stabilizers:
            anc = ancilla_map_z[stab.check_index]
            for dq in stab.data_support:
                pairs.append((dq, anc))
        return pairs

    def to_dict(self) -> Dict[str, object]:
        return {
            "profile_id": self.profile.profile_id,
            "distance": self.profile.distance,
            "n_x_checks": self.n_x,
            "n_z_checks": self.n_z,
            "x_stabilizers": [
                {"index": s.check_index, "support": list(s.data_support), "weight": s.weight}
                for s in self.x_stabilizers
            ],
            "z_stabilizers": [
                {"index": s.check_index, "support": list(s.data_support), "weight": s.weight}
                for s in self.z_stabilizers
            ],
        }
