"""Final Transversal Data Measurement (Layer 1 — WP 1.4 required addition)."""

from __future__ import annotations

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister


def append_final_data_measurement(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    final_creg: ClassicalRegister,
    *,
    logical_basis: str = "Z",
) -> None:
    """Measure all data qubits in Z basis (or Hadamard-rotated X basis)."""
    basis = logical_basis.upper()
    if basis == "X":
        for q in data_reg:
            qc.h(q)
    elif basis != "Z":
        raise ValueError(f"Unsupported logical_basis '{logical_basis}'")
    qc.barrier(label=f"final_meas_{basis}")
    qc.measure(data_reg, final_creg)
