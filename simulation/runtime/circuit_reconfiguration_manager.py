"""Circuit Reconfiguration Manager enforcing safe boundaries (AVID V4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import (
    DynamicCircuitConfig,
    DynamicCircuitManager,
)


@dataclass(frozen=True)
class ReconfigurationAuditEntry:
    config_id: str
    config_version: str
    distance: int
    rounds: int
    accepted: bool
    logical_circuit_hash: str
    reason: str


class CircuitReconfigurationManager(DynamicCircuitManager):
    """Enforces versioned per-circuit/per-epoch reconfiguration with audit trail & rollback."""

    def __init__(self) -> None:
        super().__init__()
        self.audit_log: List[ReconfigurationAuditEntry] = []

    def reconfigure(
        self,
        cfg: DynamicCircuitConfig,
        *,
        safe_boundary: bool = True,
        allow_mid_round: bool = False,
    ):
        if not safe_boundary and not allow_mid_round:
            entry = ReconfigurationAuditEntry(
                config_id=cfg.config_id,
                config_version=cfg.config_version,
                distance=cfg.distance,
                rounds=cfg.rounds,
                accepted=False,
                logical_circuit_hash="",
                reason="rejected_unsafe_mid_round_boundary",
            )
            self.audit_log.append(entry)
            raise RuntimeError(
                f"Reconfiguration {cfg.config_id!r} rejected: not at safe boundary"
            )
        prev_cfg = self.active_config
        try:
            built = self.build(cfg, allow_mid_round=allow_mid_round)
        except Exception as exc:
            self.audit_log.append(
                ReconfigurationAuditEntry(
                    config_id=cfg.config_id,
                    config_version=cfg.config_version,
                    distance=cfg.distance,
                    rounds=cfg.rounds,
                    accepted=False,
                    logical_circuit_hash="",
                    reason=f"rolled_back:{type(exc).__name__}:{exc}",
                )
            )
            # Confirm previous active_config was preserved by DynamicCircuitManager rollback.
            assert self.active_config == prev_cfg
            raise
        self.audit_log.append(
            ReconfigurationAuditEntry(
                config_id=cfg.config_id,
                config_version=cfg.config_version,
                distance=cfg.distance,
                rounds=cfg.rounds,
                accepted=True,
                logical_circuit_hash=built.logical_circuit_hash,
                reason="committed",
            )
        )
        return built

    def audit_summary(self) -> Dict[str, Any]:
        accepted = sum(1 for e in self.audit_log if e.accepted)
        rejected = len(self.audit_log) - accepted
        return {
            "total_requests": len(self.audit_log),
            "accepted": accepted,
            "rejected": rejected,
        }
