"""Spectator Crosstalk Mapper constrained strictly to graph neighbors (AVID V4 — WP 3)."""

from __future__ import annotations

from typing import Dict, Iterable, List, Set, Tuple

from simulation.stimulus.hardware.noise_models.correlated_noise_model import CorrelatedPairEvent


def find_spectator_edges(
    active_qubits: Iterable[int],
    coupling_edges: Iterable[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    active: Set[int] = {int(q) for q in active_qubits}
    spectators: Set[Tuple[int, int]] = set()
    for u, v in coupling_edges:
        iu, iv = int(u), int(v)
        if (iu in active) ^ (iv in active):
            spectators.add((iu, iv))
    return sorted(spectators)


def build_spectator_events(
    active_qubits: Iterable[int],
    coupling_edges: Iterable[Tuple[int, int]],
    *,
    spectator_rate: float = 0.006,
    pauli_type: str = "ZZ",
    trigger_gate: str = "cx",
) -> List[CorrelatedPairEvent]:
    if not (0.0 <= spectator_rate <= 1.0):
        raise ValueError(f"spectator_rate out of bounds: {spectator_rate}")
    edges = find_spectator_edges(active_qubits, coupling_edges)
    if spectator_rate == 0.0:
        return []
    return [
        CorrelatedPairEvent(
            pair=e,
            pauli_type=pauli_type,
            event_rate=float(spectator_rate),
            trigger_gate=trigger_gate,
            temporal_law="spectator_concurrent",
            provenance_label="declared_synthetic_spectator",
        )
        for e in edges
    ]
