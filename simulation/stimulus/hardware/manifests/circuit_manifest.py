"""Circuit Manifest Builder (Layer 1 — WP 1.5)."""

from __future__ import annotations

from typing import Dict

from simulation.stimulus.hardware.circuits.circuit_transpiler import TranspiledCircuitBundle
from simulation.stimulus.hardware.circuits.surface_code_circuit import BuiltSurfaceCodeCircuit
from simulation.stimulus.hardware.topology.connectivity_validator import PhysicalLayout


def build_circuit_manifest(
    built: BuiltSurfaceCodeCircuit,
    transpiled: TranspiledCircuitBundle,
    layout: PhysicalLayout,
) -> Dict[str, object]:
    return {
        "manifest_type": "circuit_manifest_v1",
        "code_profile": built.profile.to_summary_dict(),
        "circuit_spec": {
            "rounds": built.spec.rounds,
            "logical_basis": built.spec.logical_basis,
            "initial_logical_bit": built.spec.initial_logical_bit,
            "ancilla_strategy": built.spec.ancilla_strategy,
            "include_final_data_measurement": built.spec.include_final_data_measurement,
        },
        "register_layout": built.register_layout.to_dict(),
        "physical_layout": layout.to_dict(),
        "transpilation": transpiled.to_metadata_dict(),
    }
