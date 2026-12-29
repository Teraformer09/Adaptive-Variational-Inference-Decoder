"""Noise Model Validator & Audit Helpers (Layer 1 — WP 2.2 & 2.3)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from qiskit_aer.noise import NoiseModel


def validate_noise_model(noise_model: NoiseModel, *, tol: float = 1.0e-8) -> Dict[str, object]:
    """Verify Aer NoiseModel readout normalization and gate-channel CPTP/probability bounds."""
    errors: List[str] = []
    n_gate_errors = 0
    n_readout_errors = 0

    for gate, qmap in noise_model._local_quantum_errors.items():
        for qtuple, qerr in qmap.items():
            n_gate_errors += 1
            probs = np.asarray(qerr.probabilities, dtype=float)
            if np.any(probs < -tol) or np.any(probs > 1.0 + tol):
                errors.append(f"Gate error probability out of bounds on {gate}{qtuple}")
            if abs(float(np.sum(probs)) - 1.0) > tol:
                errors.append(f"Gate error probabilities on {gate}{qtuple} sum to {float(np.sum(probs))}")

    for qtuple, rerr in noise_model._local_readout_errors.items():
        n_readout_errors += 1
        mat = np.asarray(rerr.probabilities, dtype=float)
        if np.any(mat < -tol) or np.any(mat > 1.0 + tol):
            errors.append(f"Readout matrix entry out of bounds on qubit {qtuple}")
        row_sums = np.sum(mat, axis=1)
        if not np.allclose(row_sums, 1.0, atol=tol):
            errors.append(f"Readout matrix row sums invalid on qubit {qtuple}: {row_sums.tolist()}")

    return {
        "is_valid": len(errors) == 0,
        "n_gate_error_entries": n_gate_errors,
        "n_readout_error_entries": n_readout_errors,
        "errors": errors,
    }
