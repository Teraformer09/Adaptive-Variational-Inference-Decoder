"""Phase 10 robustness test (T113): Invalid circuit reconfiguration preserves previous valid state."""

from __future__ import annotations

import pytest

from simulation.runtime.circuit_reconfiguration_manager import CircuitReconfigurationManager
from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig


def test_invalid_reconfiguration_preserves_active_circuit():
    mgr = CircuitReconfigurationManager()
    good = DynamicCircuitConfig(
        config_id="good",
        config_version="v4.0",
        distance=3,
        rounds=2,
        logical_basis="Z",
        initial_logical_bit=0,
        ancilla_strategy="one_per_check",
        schedule_mode="sequential_css",
    )
    mgr.reconfigure(good, safe_boundary=True)

    for bad_kwargs in (
        {"distance": 4},
        {"rounds": 0},
        {"logical_basis": "Y"},
    ):
        kwargs = {
            "config_id": "bad",
            "config_version": "v4.1",
            "distance": 3,
            "rounds": 2,
            "logical_basis": "Z",
            "initial_logical_bit": 0,
            "ancilla_strategy": "one_per_check",
            "schedule_mode": "sequential_css",
        }
        kwargs.update(bad_kwargs)
        with pytest.raises(Exception):
            mgr.reconfigure(DynamicCircuitConfig(**kwargs), safe_boundary=True)
        assert mgr.active_config == good
