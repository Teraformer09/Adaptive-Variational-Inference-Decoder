"""
Correlated Multi-Qubit Stochastic Noise Model (Layer 1 — WP 2.3).

Represents explicit two-qubit Pauli events (`ZZ`, `XX`, `XZ`, etc.) without
ever silently factoring them into independent single-qubit errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from qiskit_aer.noise import NoiseModel

from simulation.stimulus.hardware.noise_models.pauli_channel_model import PauliChannelSpec


@dataclass(frozen=True)
class CorrelatedPairEvent:
    pair: Tuple[int, int]
    pauli_type: str             # e.g. "ZZ", "XX", "XZ"
    event_rate: float           # probability per trigger gate
    trigger_gate: str           # e.g. "cx", "cz", "ecr"
    temporal_law: str           # e.g. "iid_per_gate", "markov_burst"
    provenance_label: str       # e.g. "declared_synthetic_assumption", "characterization", "pulse_hamiltonian_twirl"

    def validate(self) -> None:
        if len(self.pair) != 2 or self.pair[0] == self.pair[1]:
            raise ValueError(f"Invalid qubit pair {self.pair}")
        pt = self.pauli_type.upper()
        if len(pt) != 2 or any(ch not in "IXYZ" for ch in pt) or pt == "II":
            raise ValueError(f"Invalid correlated Pauli type '{self.pauli_type}'")
        if not (0.0 <= self.event_rate <= 1.0):
            raise ValueError(f"Correlated event_rate out of bounds: {self.event_rate}")
        if not self.provenance_label:
            raise ValueError("CorrelatedPairEvent requires an explicit provenance_label")

    def to_pauli_channel(self) -> PauliChannelSpec:
        self.validate()
        p = self.event_rate
        return PauliChannelSpec(
            labels=("II", self.pauli_type.upper()),
            probabilities=(1.0 - p, p),
            provenance=self.provenance_label,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "pair": list(self.pair),
            "pauli_type": self.pauli_type.upper(),
            "event_rate": self.event_rate,
            "trigger_gate": self.trigger_gate,
            "temporal_law": self.temporal_law,
            "provenance_label": self.provenance_label,
        }


def attach_correlated_events(
    noise_model: NoiseModel,
    events: List[CorrelatedPairEvent],
) -> List[Dict[str, object]]:
    """
    Attach explicit multi-qubit Pauli events onto their exact physical pairs.
    If multiple correlated events target the same (trigger_gate, pair), compose
    their joint 16-entry Pauli channel directly (no factorization into singles).
    """
    grouped: Dict[Tuple[str, Tuple[int, int]], List[CorrelatedPairEvent]] = {}
    for ev in events:
        ev.validate()
        grouped.setdefault((ev.trigger_gate.lower(), ev.pair), []).append(ev)

    audit: List[Dict[str, object]] = []
    for (gate, pair), ev_list in sorted(grouped.items()):
        # Start with identity II; compose each independent correlated event exactly over GF(2) Pauli group
        dist: Dict[str, float] = {"II": 1.0}
        provs: List[str] = []
        for ev in ev_list:
            provs.append(ev.provenance_label)
            p = ev.event_rate
            nxt: Dict[str, float] = {}
            for lbl, prob in dist.items():
                nxt[lbl] = nxt.get(lbl, 0.0) + prob * (1.0 - p)
                prod = _pauli_mul_label(lbl, ev.pauli_type.upper())
                nxt[prod] = nxt.get(prod, 0.0) + prob * p
            dist = nxt
        labels = tuple(sorted(dist.keys()))
        probs = tuple(dist[k] for k in labels)
        spec = PauliChannelSpec(labels=labels, probabilities=probs, provenance="+".join(sorted(set(provs))))
        spec.validate()
        # Use add_quantum_error only when the pair doesn't overwrite an existing gate error;
        # Aer NoiseModel.add_quantum_error replaces existing error on same (gate, qubits),
        # so compose with any existing local error if present.
        err = spec.to_aer_error()
        existing = noise_model._local_quantum_errors.get(gate, {}).get(pair)
        if existing is not None:
            combined = existing.compose(err)
            noise_model._local_quantum_errors[gate][pair] = combined
        else:
            noise_model.add_quantum_error(err, gate, list(pair))
        audit.append(
            {
                "gate": gate,
                "pair": list(pair),
                "events": [e.to_dict() for e in ev_list],
                "non_identity_probability": float(1.0 - dist.get("II", 0.0)),
                "factorized_into_singles": False,
                "status": "bound_joint_correlated_channel",
            }
        )
    return audit


_MUL_TABLE = {
    ("I", "I"): "I", ("I", "X"): "X", ("I", "Y"): "Y", ("I", "Z"): "Z",
    ("X", "I"): "X", ("X", "X"): "I", ("X", "Y"): "Z", ("X", "Z"): "Y",
    ("Y", "I"): "Y", ("Y", "X"): "Z", ("Y", "Y"): "I", ("Y", "Z"): "X",
    ("Z", "I"): "Z", ("Z", "X"): "Y", ("Z", "Y"): "X", ("Z", "Z"): "I",
}


def _pauli_mul_label(a: str, b: str) -> str:
    return "".join(_MUL_TABLE[(x, y)] for x, y in zip(a, b))
