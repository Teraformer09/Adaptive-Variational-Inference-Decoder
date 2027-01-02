"""
Stochastic Fault Injector with Strict Coherent/Stochastic Double-Counting Guard (AVID V4 — WP 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from simulation.stimulus.hardware.noise_models.correlated_noise_model import CorrelatedPairEvent


@dataclass(frozen=True)
class MechanismOwnershipLedger:
    coherent_edges: Set[Tuple[int, int]]
    stochastic_edges: Set[Tuple[int, int]]

    def validate_no_double_counting(self, events: List[CorrelatedPairEvent]) -> None:
        overlap = self.coherent_edges & self.stochastic_edges
        if overlap:
            raise ValueError(f"Double-counting forbidden: edges in both coherent and stochastic sets: {sorted(overlap)}")
        for ev in events:
            edge = (min(ev.pair), max(ev.pair))
            if edge in self.coherent_edges and ev.provenance_label != "pulse_hamiltonian_twirl":
                raise ValueError(
                    f"Edge {edge} is owned by coherent Hamiltonian; cannot also inject independent stochastic '{ev.provenance_label}'"
                )


def filter_and_validate_events(
    events: List[CorrelatedPairEvent],
    *,
    allowed_edges: Set[Tuple[int, int]],
    coherent_owned_edges: Set[Tuple[int, int]] | None = None,
) -> List[CorrelatedPairEvent]:
    norm_allowed = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in allowed_edges}
    coh = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in (coherent_owned_edges or set())}
    stoch: Set[Tuple[int, int]] = set()
    out: List[CorrelatedPairEvent] = []
    for ev in events:
        ev.validate()
        e = (min(ev.pair), max(ev.pair))
        if e not in norm_allowed:
            raise ValueError(f"Correlated event edge {e} is not in configured connectivity graph E")
        if ev.provenance_label != "pulse_hamiltonian_twirl":
            stoch.add(e)
        out.append(ev)
    MechanismOwnershipLedger(coherent_edges=coh, stochastic_edges=stoch).validate_no_double_counting(out)
    return out
