"""Measurement Register Decoder (Layer 1 — WP 3.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from simulation.reference.code_model.code_registry import CodeProfile
from simulation.stimulus.hardware.circuits.logical_observables import (
    evaluate_final_stabilizers,
    evaluate_logical_observable,
    parse_qiskit_register_bits,
)


@dataclass(frozen=True)
class DecodedShotRecord:
    shot_id: int
    raw_key: str
    sX_rounds: np.ndarray        # shape (rounds, n_x_checks), uint8
    sZ_rounds: np.ndarray        # shape (rounds, n_z_checks), uint8
    data_final: np.ndarray | None
    logical_outcome: int | None
    final_basis_stabilizers: np.ndarray | None


def decode_execution_counts(
    raw_counts: Dict[str, int],
    profile: CodeProfile,
    *,
    rounds: int,
    logical_basis: str = "Z",
    include_final_data: bool = True,
) -> List[DecodedShotRecord]:
    """Expand Qiskit MSB-first register-separated counts into deterministic shot records."""
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    expected_regs = 2 * rounds + (1 if include_final_data else 0)
    records: List[DecodedShotRecord] = []
    shot_id = 0

    for key in sorted(raw_counts.keys()):
        count = int(raw_counts[key])
        if count < 0:
            raise ValueError(f"Negative shot count {count} for key '{key}'")
        tokens = key.split(" ")
        if len(tokens) != expected_regs:
            raise ValueError(
                f"Register count mismatch in '{key}': got {len(tokens)}, expected {expected_regs}"
            )
        ordered = list(reversed(tokens))
        sx = np.stack(
            [parse_qiskit_register_bits(ordered[2 * r], profile.n_x_checks) for r in range(rounds)],
            axis=0,
        )
        sz = np.stack(
            [parse_qiskit_register_bits(ordered[2 * r + 1], profile.n_z_checks) for r in range(rounds)],
            axis=0,
        )
        data_final = None
        logical_out = None
        final_stab = None
        if include_final_data:
            data_final = parse_qiskit_register_bits(ordered[-1], profile.n_data)
            logical_out = evaluate_logical_observable(data_final, profile, logical_basis=logical_basis)
            final_stab = evaluate_final_stabilizers(data_final, profile, logical_basis=logical_basis)

        for _ in range(count):
            records.append(
                DecodedShotRecord(
                    shot_id=shot_id,
                    raw_key=key,
                    sX_rounds=sx.copy(),
                    sZ_rounds=sz.copy(),
                    data_final=data_final.copy() if data_final is not None else None,
                    logical_outcome=logical_out,
                    final_basis_stabilizers=final_stab.copy() if final_stab is not None else None,
                )
            )
            shot_id += 1
    return records
