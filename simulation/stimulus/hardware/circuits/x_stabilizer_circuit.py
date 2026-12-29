"""X-Stabilizer Measurement Subcircuit (Layer 1 — WP 1.4 required addition)."""

from __future__ import annotations

from typing import Sequence

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from simulation.stimulus.hardware.circuits.stabilizer_registry import StabilizerSpec


def append_x_stabilizer_extraction(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    anc_reg: QuantumRegister,
    creg: ClassicalRegister,
    stabilizers: Sequence[StabilizerSpec],
    *,
    reset_ancillas: bool = True,
    round_label: str = "r0",
) -> None:
    """Measure X-stabilizers (detect Z data errors): H(anc) -> CX(anc, data) -> H(anc) -> M(anc)."""
    if reset_ancillas:
        for i in range(len(stabilizers)):
            qc.reset(anc_reg[i])
    for i, stab in enumerate(stabilizers):
        anc = anc_reg[i]
        qc.h(anc)
        for dq in stab.data_support:
            qc.cx(anc, data_reg[dq])
        qc.h(anc)
        qc.measure(anc, creg[i])
    qc.barrier(label=f"sx_{round_label}")
