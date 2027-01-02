"""
Logical State Preparation (Layer 1 — WP 1.4 required addition).

Prepares product data-qubit states compatible with CSS logical initialization:
  - basis='Z': data qubits in |0>^n (or apply logical X_L for |1_L>);
    Z-stabilizers are immediately +1 eigenstates; Round 0 projects into code space.
  - basis='X': data qubits in |+>^n (or apply logical Z_L for |-_L>);
    X-stabilizers are immediately +1 eigenstates; Round 0 projects into code space.
"""

from __future__ import annotations

from qiskit import QuantumCircuit, QuantumRegister

from simulation.reference.code_model.code_registry import CodeProfile


def append_state_preparation(
    qc: QuantumCircuit,
    data_reg: QuantumRegister,
    profile: CodeProfile,
    *,
    logical_basis: str = "Z",
    initial_logical_bit: int = 0,
) -> None:
    basis = logical_basis.upper()
    if basis == "X":
        for q in data_reg:
            qc.h(q)
        if initial_logical_bit == 1:
            for idx, bit in enumerate(profile.code.logical_Z[0]):
                if int(bit) == 1:
                    qc.z(data_reg[idx])
    elif basis == "Z":
        if initial_logical_bit == 1:
            for idx, bit in enumerate(profile.code.logical_X[0]):
                if int(bit) == 1:
                    qc.x(data_reg[idx])
    else:
        raise ValueError(f"Unsupported logical_basis '{logical_basis}'")
    qc.barrier(label=f"prep_{basis}_{initial_logical_bit}")
