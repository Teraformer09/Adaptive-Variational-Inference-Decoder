"""Single-Round CSS Syndrome Extraction Composer (Layer 1 — WP 1.4)."""

from __future__ import annotations

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from simulation.stimulus.hardware.circuits.stabilizer_registry import StabilizerRegistry
from simulation.stimulus.hardware.circuits.x_stabilizer_circuit import (
    append_x_stabilizer_extraction,
)
from simulation.stimulus.hardware.circuits.z_stabilizer_circuit import (
    append_z_stabilizer_extraction,
)


def append_syndrome_extraction_round(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    x_anc_reg: QuantumRegister,
    z_anc_reg: QuantumRegister,
    sx_creg: ClassicalRegister,
    sz_creg: ClassicalRegister,
    registry: StabilizerRegistry,
    *,
    round_index: int,
    reset_ancillas: bool = True,
) -> None:
    """Append one full round of X- then Z-stabilizer extraction."""
    rlabel = f"r{round_index}"
    append_x_stabilizer_extraction(
        qc,
        data_reg,
        x_anc_reg,
        sx_creg,
        registry.x_stabilizers,
        reset_ancillas=reset_ancillas,
        round_label=rlabel,
    )
    append_z_stabilizer_extraction(
        qc,
        data_reg,
        z_anc_reg,
        sz_creg,
        registry.z_stabilizers,
        reset_ancillas=reset_ancillas,
        round_label=rlabel,
    )
