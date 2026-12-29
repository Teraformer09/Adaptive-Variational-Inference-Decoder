"""Validated CPTP Pauli Channel Helpers (Layer 1 — WP 2.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from qiskit_aer.noise import QuantumError, pauli_error


@dataclass(frozen=True)
class PauliChannelSpec:
    """Immutable validated n-qubit Pauli channel specification."""

    labels: Tuple[str, ...]
    probabilities: Tuple[float, ...]
    provenance: str

    def validate(self, tol: float = 1.0e-9) -> None:
        if len(self.labels) != len(self.probabilities) or not self.labels:
            raise ValueError("labels and probabilities must be non-empty and equal length")
        n_q = len(self.labels[0])
        for lbl, p in zip(self.labels, self.probabilities):
            if len(lbl) != n_q or any(ch not in "IXYZ" for ch in lbl):
                raise ValueError(f"Invalid Pauli label '{lbl}' for {n_q}-qubit channel")
            if p < -tol or p > 1.0 + tol:
                raise ValueError(f"Pauli probability out of bounds for {lbl}: {p}")
        total = float(sum(self.probabilities))
        if abs(total - 1.0) > tol:
            raise ValueError(f"Pauli probabilities sum to {total} != 1.0 (tol={tol})")

    def to_aer_error(self) -> QuantumError:
        self.validate()
        # Clamp tiny numerical noise within tol before handing to Aer
        probs = np.clip(np.asarray(self.probabilities, dtype=float), 0.0, 1.0)
        probs = probs / probs.sum()
        return pauli_error(list(zip(self.labels, probs.tolist())))

    def to_dict(self) -> Dict[str, object]:
        return {
            "labels": list(self.labels),
            "probabilities": list(self.probabilities),
            "provenance": self.provenance,
        }


def depolarizing_as_pauli(n_qubits: int, error_rate: float, provenance: str = "calibration_depolarizing") -> PauliChannelSpec:
    """Convert scalar gate error rate into an explicit n-qubit depolarizing Pauli channel."""
    if not (0.0 <= error_rate <= 1.0):
        raise ValueError(f"Depolarizing error_rate out of bounds: {error_rate}")
    if n_qubits == 1:
        paulis = ("I", "X", "Y", "Z")
    elif n_qubits == 2:
        paulis = tuple(a + b for a in "IXYZ" for b in "IXYZ")
    else:
        raise ValueError(f"Unsupported n_qubits={n_qubits}; expected 1 or 2")
    n_non_id = len(paulis) - 1
    p_each = error_rate / n_non_id
    probs = tuple([1.0 - error_rate] + [p_each] * n_non_id)
    spec = PauliChannelSpec(labels=paulis, probabilities=probs, provenance=provenance)
    spec.validate()
    return spec
