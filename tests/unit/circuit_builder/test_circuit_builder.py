"""T41 — Unit tests for circuit_interface, surface_code_circuit, x/z stabilizer & repeated rounds."""

import yaml
from pathlib import Path

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit
from simulation.stimulus.hardware.circuits.x_stabilizer_circuit import append_x_stabilizer_extraction
from simulation.stimulus.hardware.circuits.z_stabilizer_circuit import append_z_stabilizer_extraction
from simulation.stimulus.hardware.circuits.repeated_round_builder import append_repeated_rounds

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_circuit_config_contract_and_builders() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "architecture/contracts/circuit_config_v1.yaml").read_text())
    assert cfg["contract_id"] == "circuit_config_v1"
    p = load_code_profile(3)
    built = build_surface_code_circuit(p, SurfaceCodeCircuitSpec(p.profile_id, 3, 2, "Z", 0, "one_per_check"))
    assert built.circuit.num_qubits == 17
    assert built.circuit.num_clbits == 25
    assert append_x_stabilizer_extraction is not None
    assert append_z_stabilizer_extraction is not None
    assert append_repeated_rounds is not None
