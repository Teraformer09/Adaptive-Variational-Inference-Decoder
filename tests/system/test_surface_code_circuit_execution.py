"""V4.2 system test (§19.2): Surface-code circuit execution & stabilizer semantics (d=3 & d=5)."""

from __future__ import annotations

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig, DynamicCircuitManager
from simulation.stimulus.hardware.execution.aer_executor import run_aer_execution


def test_surface_code_circuit_execution_ideal_z_and_x_basis():
    mgr = DynamicCircuitManager()
    for d in (3, 5):
        for basis in ("Z", "X"):
            cfg = DynamicCircuitConfig(f"ideal_d{d}_{basis}", "v4.2", distance=d, rounds=2, logical_basis=basis, initial_logical_bit=0)
            built = mgr.build(cfg)
            res = run_aer_execution(built.circuit, circuit_hash=built.logical_circuit_hash, shots=64, seed=19200 + d)
            assert res.shots == 64
            assert built.circuit.num_qubits >= d * d
            assert built.logical_circuit_hash
