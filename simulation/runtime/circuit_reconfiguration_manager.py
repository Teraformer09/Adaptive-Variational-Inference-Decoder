"""Circuit Reconfiguration Manager enforcing safe boundaries (AVID V4)."""

from __future__ import annotations

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import (
    DynamicCircuitConfig,
    DynamicCircuitManager,
)


class CircuitReconfigurationManager(DynamicCircuitManager):
    """Enforces versioned per-circuit/per-epoch reconfiguration with audit trail."""

    def reconfigure(self, cfg: DynamicCircuitConfig):
        return self.build(cfg, allow_mid_round=False)
