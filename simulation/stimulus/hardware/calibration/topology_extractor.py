"""Topology Coupling-Edge Extractor (Layer 1 — WP 1.2)."""

from __future__ import annotations

from typing import Any, Dict, List

from simulation.stimulus.hardware.calibration.calibration_snapshot import CouplingEdge
from simulation.stimulus.hardware.calibration.gate_duration_extractor import extract_gate_duration_s
from simulation.stimulus.hardware.calibration.gate_error_extractor import extract_gate_error


def extract_coupling_edges(raw: Dict[str, Any]) -> List[CouplingEdge]:
    edges: List[CouplingEdge] = []
    for e in raw.get("coupling_edges", []):
        edges.append(
            CouplingEdge(
                control=int(e["control"]),
                target=int(e["target"]),
                gate_name=str(e.get("gate_name", "cx")).lower(),
                duration_s=extract_gate_duration_s(e),
                error_rate=extract_gate_error(e),
            )
        )
    return edges
