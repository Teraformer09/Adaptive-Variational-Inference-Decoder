"""Repeated-Round Stabilizer Extraction Builder (Layer 1 — WP 1.4)."""

from __future__ import annotations

from typing import Sequence, Tuple

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from simulation.stimulus.hardware.circuits.stabilizer_registry import StabilizerRegistry
from simulation.stimulus.hardware.circuits.syndrome_extraction import (
    append_syndrome_extraction_round,
)


def append_repeated_rounds(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    x_anc_reg: QuantumRegister,
    z_anc_reg: QuantumRegister,
    sx_cregs: Sequence[ClassicalRegister],
    sz_cregs: Sequence[ClassicalRegister],
    registry: StabilizerRegistry,
    *,
    rounds: int,
    injected_faults: Sequence[Tuple[int, str, int]] = (),
) -> None:
    """Append `rounds` repeated extraction rounds with optional deterministic Pauli fault injection."""
    faults_by_round = {}
    for r_idx, pauli, q_idx in injected_faults:
        faults_by_round.setdefault(r_idx, []).append((pauli.upper(), q_idx))

    for r in range(rounds):
        for pauli, q_idx in faults_by_round.get(r, ()):
            if q_idx >= len(data_reg):
                raise ValueError(f"Injected fault qubit {q_idx} >= n_data={len(data_reg)}")
            if pauli == "X":
                qc.x(data_reg[q_idx])
            elif pauli == "Z":
                qc.z(data_reg[q_idx])
            elif pauli == "Y":
                qc.y(data_reg[q_idx])
        if faults_by_round.get(r):
            qc.barrier(label=f"fault_r{r}")

        append_syndrome_extraction_round(
            qc,
            data_reg,
            x_anc_reg,
            z_anc_reg,
            sx_cregs[r],
            sz_cregs[r],
            registry,
            round_index=r,
            reset_ancillas=True,
        )
