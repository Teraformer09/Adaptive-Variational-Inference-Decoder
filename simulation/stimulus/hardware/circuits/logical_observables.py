"""
Logical Observable Evaluation (Layer 1 — WP 1.4 required addition).

Computes logical X_L / Z_L parity and implied stabilizer syndromes from final
data-qubit measurement bitstrings (explicitly indexed q0..q_{n-1}, never assumed).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from simulation.reference.code_model.code_registry import CodeProfile


def evaluate_logical_observable(
    data_bits: np.ndarray,
    profile: CodeProfile,
    *,
    logical_basis: str = "Z",
) -> int:
    """Evaluate parity of Z_L (for Z basis) or X_L (for X basis) over data bits."""
    bits = np.asarray(data_bits, dtype=np.uint8)
    if bits.shape != (profile.n_data,):
        raise ValueError(f"Expected data_bits shape ({profile.n_data},), got {bits.shape}")
    basis = logical_basis.upper()
    if basis == "Z":
        op = profile.code.logical_Z[0]
    elif basis == "X":
        op = profile.code.logical_X[0]
    else:
        raise ValueError(f"Unsupported logical_basis '{logical_basis}'")
    return int(np.dot(op, bits) % 2)


def evaluate_final_stabilizers(
    data_bits: np.ndarray,
    profile: CodeProfile,
    *,
    logical_basis: str = "Z",
) -> np.ndarray:
    """Compute implied Z-check (for Z basis) or X-check (for X basis) parities from final data readout."""
    bits = np.asarray(data_bits, dtype=np.uint8)
    basis = logical_basis.upper()
    if basis == "Z":
        return (profile.code.Hz @ bits) % 2
    if basis == "X":
        return (profile.code.Hx @ bits) % 2
    raise ValueError(f"Unsupported logical_basis '{logical_basis}'")


def parse_qiskit_register_bits(bitstring_msb_first: str, width: int) -> np.ndarray:
    """Convert Qiskit MSB-first classical register string into qubit-index-ordered array [b0, ..., b_{w-1}]."""
    cleaned = bitstring_msb_first.replace(" ", "")
    if len(cleaned) != width:
        raise ValueError(f"Expected register width {width}, got '{cleaned}' (len={len(cleaned)})")
    return np.array([int(ch) for ch in reversed(cleaned)], dtype=np.uint8)


def extract_round_records_from_counts(
    counts: Dict[str, int],
    profile: CodeProfile,
    *,
    rounds: int,
    logical_basis: str = "Z",
    include_final_data: bool = True,
) -> List[Dict[str, object]]:
    """
    Decode Qiskit `get_counts()` keys into explicit per-round `sX`, `sZ`, and logical outcomes.
    Qiskit orders space-separated classical registers in REVERSE creation order:
      last created (`data_final`, `sz_r{R-1}`, `sx_r{R-1}`, ..., `sz_r0`, `sx_r0`).
    """
    expected_regs = 2 * rounds + (1 if include_final_data else 0)
    records: List[Dict[str, object]] = []

    for key, count in counts.items():
        tokens = key.split(" ")
        if len(tokens) != expected_regs:
            raise ValueError(f"Count key '{key}' has {len(tokens)} registers, expected {expected_regs}")
        # Reverse so index 0 is sx_r0, 1 is sz_r0, ..., 2*rounds is data_final
        ordered = list(reversed(tokens))
        sx_rounds = [
            parse_qiskit_register_bits(ordered[2 * r], profile.n_x_checks).tolist()
            for r in range(rounds)
        ]
        sz_rounds = [
            parse_qiskit_register_bits(ordered[2 * r + 1], profile.n_z_checks).tolist()
            for r in range(rounds)
        ]
        entry: Dict[str, object] = {
            "count": int(count),
            "raw_key": key,
            "sX_rounds": sx_rounds,
            "sZ_rounds": sz_rounds,
        }
        if include_final_data:
            data_bits = parse_qiskit_register_bits(ordered[-1], profile.n_data)
            entry["data_final"] = data_bits.tolist()
            entry["logical_outcome"] = evaluate_logical_observable(
                data_bits, profile, logical_basis=logical_basis
            )
            entry["final_basis_stabilizers"] = evaluate_final_stabilizers(
                data_bits, profile, logical_basis=logical_basis
            ).tolist()
        records.append(entry)
    return records
