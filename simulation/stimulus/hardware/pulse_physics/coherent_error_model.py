"""Coherent Error & Pauli-Twirl Extraction Model (Layer 1 — WP 2.4–2.5)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from simulation.stimulus.hardware.pulse_physics.hamiltonian_model import kron_pauli


def average_gate_infidelity(U_ideal: np.ndarray, U_actual: np.ndarray) -> float:
    """Compute exact d-dimensional average gate infidelity between two unitaries."""
    dim = U_ideal.shape[0]
    overlap = np.trace(U_ideal.conj().T @ U_actual)
    fid = (float(np.abs(overlap) ** 2) + dim) / (dim * (dim + 1))
    return float(max(0.0, min(1.0, 1.0 - fid)))


def pauli_twirl_channel_2q(U_error: np.ndarray) -> Tuple[Tuple[str, ...], Tuple[float, ...]]:
    """
    Exact Pauli-twirled stochastic approximation of a 2-qubit coherent error unitary E:
      E_twirl(rho) = sum_P p_P P rho P,  where p_P = |Tr(P E)|^2 / 16.
    Note: discards off-diagonal coherent interference — classified explicitly as
    `expected_coherent_vs_pauli_difference` in cross-path validation.
    """
    labels = tuple(a + b for a in "IXYZ" for b in "IXYZ")
    probs = []
    for lbl in labels:
        P = kron_pauli(lbl)
        c = np.trace(P @ U_error) / 4.0
        probs.append(float(np.abs(c) ** 2))
    arr = np.asarray(probs, dtype=float)
    arr = arr / float(np.sum(arr))
    return labels, tuple(arr.tolist())


def summarize_coherent_vs_pauli(U_ideal: np.ndarray, U_actual: np.ndarray) -> Dict[str, object]:
    E = U_ideal.conj().T @ U_actual
    labels, probs = pauli_twirl_channel_2q(E)
    infid = average_gate_infidelity(U_ideal, U_actual)
    non_id_mass = float(1.0 - probs[0])
    # Off-diagonal Pauli coefficients measure coherent rotation not captured by Pauli channel
    max_offdiag_amp = max(
        float(abs(np.trace(kron_pauli(lbl) @ E) / 4.0)) for lbl in labels[1:]
    )
    return {
        "average_gate_infidelity": infid,
        "twirled_pauli_labels": list(labels),
        "twirled_pauli_probabilities": list(probs),
        "twirled_non_identity_probability": non_id_mass,
        "coherent_max_offdiag_amplitude": max_offdiag_amp,
        "discrepancy_class": "expected_coherent_vs_pauli_difference",
    }
