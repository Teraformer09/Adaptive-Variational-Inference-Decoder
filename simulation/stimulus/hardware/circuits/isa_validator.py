"""
ISA Validator (Layer 1 — WP 1.5).

Verifies that a transpiled circuit contains only supported basis instructions,
respects the target coupling map for all two-qubit gates, and records final
layout/operation metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

from qiskit import QuantumCircuit

_NON_UNITARY_ALLOWED = {"measure", "reset", "barrier", "delay"}


@dataclass(frozen=True)
class ISAValidationReport:
    is_valid: bool
    basis_gates_checked: Tuple[str, ...]
    unsupported_instructions: Tuple[str, ...]
    illegal_two_qubit_edges: Tuple[Tuple[int, int], ...]
    operation_counts: Dict[str, int]
    depth: int
    errors: Tuple[str, ...]


def validate_isa_circuit(
    qc: QuantumCircuit,
    *,
    basis_gates: Iterable[str],
    coupling_edges: Optional[Iterable[Tuple[int, int]]] = None,
    directed_coupling: bool = True,
) -> ISAValidationReport:
    allowed: Set[str] = {g.lower() for g in basis_gates} | _NON_UNITARY_ALLOWED
    edge_set: Optional[Set[Tuple[int, int]]] = None
    if coupling_edges is not None:
        raw = {(int(u), int(v)) for u, v in coupling_edges}
        edge_set = raw if directed_coupling else (raw | {(v, u) for u, v in raw})

    unsupported: Set[str] = set()
    illegal_edges: Set[Tuple[int, int]] = set()
    op_counts: Dict[str, int] = {}

    for inst in qc.data:
        name = inst.operation.name.lower()
        op_counts[name] = op_counts.get(name, 0) + 1
        if name not in allowed:
            unsupported.add(name)
        if edge_set is not None and name not in _NON_UNITARY_ALLOWED and len(inst.qubits) == 2:
            u = qc.find_bit(inst.qubits[0]).index
            v = qc.find_bit(inst.qubits[1]).index
            if (u, v) not in edge_set:
                illegal_edges.add((u, v))

    errors: List[str] = []
    if unsupported:
        errors.append(f"Unsupported ISA instructions: {sorted(unsupported)}")
    if illegal_edges:
        errors.append(f"Illegal two-qubit edges: {sorted(illegal_edges)}")

    return ISAValidationReport(
        is_valid=len(errors) == 0,
        basis_gates_checked=tuple(sorted(allowed)),
        unsupported_instructions=tuple(sorted(unsupported)),
        illegal_two_qubit_edges=tuple(sorted(illegal_edges)),
        operation_counts=op_counts,
        depth=int(qc.depth()),
        errors=tuple(errors),
    )
