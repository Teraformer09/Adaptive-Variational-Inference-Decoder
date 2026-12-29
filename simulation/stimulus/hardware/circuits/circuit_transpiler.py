"""
ISA Circuit Transpiler (Layer 1 — WP 1.5).

Transpiles a logical `BuiltSurfaceCodeCircuit` to a backend's basis gates and
coupling map (or `Target`), validates instruction support, records exact final
physical layout, and computes the post-transpile circuit hash.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

from simulation.stimulus.hardware.circuits.isa_validator import (
    ISAValidationReport,
    validate_isa_circuit,
)
from simulation.stimulus.hardware.circuits.surface_code_circuit import (
    BuiltSurfaceCodeCircuit,
    compute_circuit_hash,
)


@dataclass(frozen=True)
class TranspiledCircuitBundle:
    logical_circuit_hash: str
    transpiled_circuit: QuantumCircuit
    transpiled_circuit_hash: str
    initial_layout: Tuple[int, ...]
    final_layout: Tuple[int, ...]
    basis_gates: Tuple[str, ...]
    optimization_level: int
    seed_transpiler: int
    isa_report: ISAValidationReport

    def to_metadata_dict(self) -> Dict[str, object]:
        return {
            "logical_circuit_hash": self.logical_circuit_hash,
            "transpiled_circuit_hash": self.transpiled_circuit_hash,
            "initial_layout": list(self.initial_layout),
            "final_layout": list(self.final_layout),
            "basis_gates": list(self.basis_gates),
            "optimization_level": self.optimization_level,
            "seed_transpiler": self.seed_transpiler,
            "depth": self.isa_report.depth,
            "operation_counts": self.isa_report.operation_counts,
            "isa_valid": self.isa_report.is_valid,
            "isa_errors": list(self.isa_report.errors),
        }


def transpile_to_isa(
    built: BuiltSurfaceCodeCircuit,
    *,
    basis_gates: Sequence[str],
    coupling_edges: Optional[Sequence[Tuple[int, int]]] = None,
    initial_layout: Optional[Sequence[int]] = None,
    directed_coupling: bool = True,
    optimization_level: int = 1,
    seed_transpiler: int = 2026,
) -> TranspiledCircuitBundle:
    """Transpile and validate a BuiltSurfaceCodeCircuit against backend ISA rules."""
    qc = built.circuit
    n_logical = qc.num_qubits
    chosen_init = tuple(int(q) for q in (initial_layout if initial_layout is not None else range(n_logical)))
    if len(chosen_init) != n_logical:
        raise ValueError(f"initial_layout length {len(chosen_init)} != circuit num_qubits {n_logical}")

    cmap = None
    if coupling_edges is not None:
        edges = [[int(u), int(v)] for u, v in coupling_edges]
        if not directed_coupling:
            edges = edges + [[v, u] for u, v in edges]
        cmap = CouplingMap(edges)

    tqc = transpile(
        qc,
        basis_gates=list(basis_gates),
        coupling_map=cmap,
        initial_layout=list(chosen_init),
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
    )

    if tqc.layout is not None and tqc.layout.initial_index_layout() is not None:
        final_layout = tuple(int(i) for i in tqc.layout.final_index_layout())
    else:
        final_layout = chosen_init

    report = validate_isa_circuit(
        tqc,
        basis_gates=basis_gates,
        coupling_edges=coupling_edges,
        directed_coupling=directed_coupling,
    )
    if not report.is_valid:
        raise ValueError(f"Transpiled ISA validation failed: {report.errors}")

    return TranspiledCircuitBundle(
        logical_circuit_hash=built.logical_circuit_hash,
        transpiled_circuit=tqc,
        transpiled_circuit_hash=compute_circuit_hash(tqc),
        initial_layout=chosen_init,
        final_layout=final_layout,
        basis_gates=tuple(basis_gates),
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
        isa_report=report,
    )
