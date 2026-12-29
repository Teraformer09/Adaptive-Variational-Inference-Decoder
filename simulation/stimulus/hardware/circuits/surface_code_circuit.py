"""
Profile-Driven Rotated Surface-Code Circuit Builder (Layer 1 — WP 1.4).

Constructs complete logical-error experiment circuits for any validated
`CodeProfile` (d=3 or d=5) with explicit ancilla resource modeling.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Tuple

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm2

from simulation.reference.code_model.code_registry import CodeProfile
from simulation.stimulus.hardware.circuits.circuit_interface import (
    RegisterLayout,
    SurfaceCodeCircuitSpec,
)
from simulation.stimulus.hardware.circuits.final_data_measurement import (
    append_final_data_measurement,
)
from simulation.stimulus.hardware.circuits.repeated_round_builder import (
    append_repeated_rounds,
)
from simulation.stimulus.hardware.circuits.stabilizer_registry import StabilizerRegistry
from simulation.stimulus.hardware.circuits.state_preparation import (
    append_state_preparation,
)


@dataclass(frozen=True)
class BuiltSurfaceCodeCircuit:
    spec: SurfaceCodeCircuitSpec
    profile: CodeProfile
    circuit: QuantumCircuit
    register_layout: RegisterLayout
    registry: StabilizerRegistry
    logical_circuit_hash: str

    def to_qasm2(self) -> str:
        return qasm2.dumps(self.circuit)


def compute_circuit_hash(qc: QuantumCircuit) -> str:
    """Compute a deterministic SHA-256 hash over canonical OpenQASM 2 serialization."""
    serialized = qasm2.dumps(qc).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def build_surface_code_circuit(
    profile: CodeProfile,
    spec: SurfaceCodeCircuitSpec,
) -> BuiltSurfaceCodeCircuit:
    """Build a complete ideal repeated-round rotated surface-code circuit."""
    spec.validate()
    if spec.profile_id != profile.profile_id:
        raise ValueError(f"Spec profile_id '{spec.profile_id}' != loaded '{profile.profile_id}'")
    if spec.distance != profile.distance:
        raise ValueError(f"Spec distance {spec.distance} != profile distance {profile.distance}")

    registry = StabilizerRegistry(profile)
    data_reg = QuantumRegister(profile.n_data, "data")
    if spec.ancilla_strategy == "one_per_check":
        x_anc_reg = QuantumRegister(profile.n_x_checks, "anc_x")
        z_anc_reg = QuantumRegister(profile.n_z_checks, "anc_z")
        qc = QuantumCircuit(data_reg, x_anc_reg, z_anc_reg, name=f"avid_{profile.profile_id}_r{spec.rounds}")
        x_anc_idx = tuple(range(profile.n_data, profile.n_data + profile.n_x_checks))
        z_anc_idx = tuple(
            range(
                profile.n_data + profile.n_x_checks,
                profile.n_data + profile.n_x_checks + profile.n_z_checks,
            )
        )
    else:
        # Reused basis ancillas: share max(n_x, n_z) physical ancillas between X and Z halves
        n_shared = max(profile.n_x_checks, profile.n_z_checks)
        shared_anc = QuantumRegister(n_shared, "anc_shared")
        x_anc_reg = shared_anc
        z_anc_reg = shared_anc
        qc = QuantumCircuit(data_reg, shared_anc, name=f"avid_{profile.profile_id}_reuse_r{spec.rounds}")
        x_anc_idx = tuple(range(profile.n_data, profile.n_data + profile.n_x_checks))
        z_anc_idx = tuple(range(profile.n_data, profile.n_data + profile.n_z_checks))

    sx_cregs: list[ClassicalRegister] = []
    sz_cregs: list[ClassicalRegister] = []
    for r in range(spec.rounds):
        sx = ClassicalRegister(profile.n_x_checks, f"sx_r{r}")
        sz = ClassicalRegister(profile.n_z_checks, f"sz_r{r}")
        qc.add_register(sx)
        qc.add_register(sz)
        sx_cregs.append(sx)
        sz_cregs.append(sz)

    final_name = "data_final"
    if spec.include_final_data_measurement:
        final_creg = ClassicalRegister(profile.n_data, final_name)
        qc.add_register(final_creg)
    else:
        final_creg = None

    append_state_preparation(
        qc,
        data_reg,
        profile,
        logical_basis=spec.logical_basis,
        initial_logical_bit=spec.initial_logical_bit,
    )
    append_repeated_rounds(
        qc,
        data_reg,
        x_anc_reg,
        z_anc_reg,
        sx_cregs,
        sz_cregs,
        registry,
        rounds=spec.rounds,
        injected_faults=spec.injected_faults,
    )
    if final_creg is not None:
        append_final_data_measurement(qc, data_reg, final_creg, logical_basis=spec.logical_basis)

    reg_layout = RegisterLayout(
        data_register="data",
        data_qubits=tuple(range(profile.n_data)),
        x_ancilla_register=x_anc_reg.name,
        x_ancilla_qubits=x_anc_idx,
        z_ancilla_register=z_anc_reg.name,
        z_ancilla_qubits=z_anc_idx,
        x_round_registers=tuple(c.name for c in sx_cregs),
        z_round_registers=tuple(c.name for c in sz_cregs),
        final_data_register=final_name if final_creg is not None else "",
        ancilla_strategy=spec.ancilla_strategy,
    )
    return BuiltSurfaceCodeCircuit(
        spec=spec,
        profile=profile,
        circuit=qc,
        register_layout=reg_layout,
        registry=registry,
        logical_circuit_hash=compute_circuit_hash(qc),
    )
