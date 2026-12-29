"""
Canonical Tanner Graph Builder (Layer 1 Hardware Integration — WP 1.1).

Generates X- and Z-basis Tanner adjacency representations strictly from a
validated `CodeProfile` / `RotatedSurfaceCode` matrix pair with zero hardcoded
check counts or code-distance assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from simulation.reference.code_model.css_code_builder import RotatedSurfaceCode


@dataclass(frozen=True)
class TannerGraph:
    basis: str
    distance: int
    n_data: int
    n_checks: int
    check_to_data: Tuple[Tuple[int, ...], ...]
    data_to_checks: Tuple[Tuple[int, ...], ...]
    edges: Tuple[Tuple[int, int], ...]
    max_check_degree: int
    max_data_degree: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "basis": self.basis,
            "distance": self.distance,
            "n_data": self.n_data,
            "n_checks": self.n_checks,
            "check_to_data": [list(row) for row in self.check_to_data],
            "data_to_checks": [list(row) for row in self.data_to_checks],
            "edges": [list(e) for e in self.edges],
            "max_check_degree": self.max_check_degree,
            "max_data_degree": self.max_data_degree,
        }


def build_tanner_graph(code: RotatedSurfaceCode, basis: str) -> TannerGraph:
    """Build an immutable Tanner graph directly from `code.Hx` (basis='X') or `code.Hz` (basis='Z')."""
    b = basis.upper()
    if b == "X":
        H = np.asarray(code.Hx, dtype=np.uint8)
    elif b == "Z":
        H = np.asarray(code.Hz, dtype=np.uint8)
    else:
        raise ValueError(f"Unsupported Tanner basis '{basis}'; expected 'X' or 'Z'")

    n_checks, n_data = H.shape
    check_to_data: List[Tuple[int, ...]] = []
    data_lists: List[List[int]] = [[] for _ in range(n_data)]
    edges: List[Tuple[int, int]] = []

    for c in range(n_checks):
        nbrs = tuple(int(q) for q in np.flatnonzero(H[c]))
        check_to_data.append(nbrs)
        for q in nbrs:
            data_lists[q].append(c)
            edges.append((c, q))

    data_to_checks = tuple(tuple(lst) for lst in data_lists)
    max_c_deg = max((len(r) for r in check_to_data), default=0)
    max_d_deg = max((len(r) for r in data_to_checks), default=0)

    return TannerGraph(
        basis=b,
        distance=code.distance,
        n_data=n_data,
        n_checks=n_checks,
        check_to_data=tuple(check_to_data),
        data_to_checks=data_to_checks,
        edges=tuple(edges),
        max_check_degree=max_c_deg,
        max_data_degree=max_d_deg,
    )
