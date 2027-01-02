"""
Dynamic Circuit Manager (AVID V4 — Layer 1A / WP 1).

Supports runtime-configurable surface-code circuits across explicit safe
boundaries (`per_circuit`, `per_epoch`): distance switching (d=3 <-> d=5),
ancilla strategy (`one_per_check` vs `reused_basis`), and extraction schedule
modes (`sequential_css`, `interleaved_xz`, `hook_mitigated_order`) — while
rejecting mid-round mutation and preserving validated CSS stabilizer semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Tuple

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from simulation.reference.code_model.code_registry import CodeProfile, load_code_profile
from simulation.stimulus.hardware.circuits.circuit_interface import (
    RegisterLayout,
    SurfaceCodeCircuitSpec,
)
from simulation.stimulus.hardware.circuits.final_data_measurement import (
    append_final_data_measurement,
)
from simulation.stimulus.hardware.circuits.stabilizer_registry import StabilizerRegistry
from simulation.stimulus.hardware.circuits.state_preparation import (
    append_state_preparation,
)
from simulation.stimulus.hardware.circuits.surface_code_circuit import (
    BuiltSurfaceCodeCircuit,
    compute_circuit_hash,
)
from simulation.stimulus.hardware.circuits.x_stabilizer_circuit import (
    append_x_stabilizer_extraction,
)
from simulation.stimulus.hardware.circuits.z_stabilizer_circuit import (
    append_z_stabilizer_extraction,
)

VALID_SCHEDULE_MODES = ("sequential_css", "interleaved_xz", "hook_mitigated_order")
VALID_BOUNDARIES = ("per_circuit", "per_epoch")


@dataclass(frozen=True)
class DynamicCircuitConfig:
    config_id: str
    config_version: str
    distance: int
    rounds: int
    logical_basis: str = "Z"
    initial_logical_bit: int = 0
    ancilla_strategy: str = "one_per_check"
    schedule_mode: str = "sequential_css"
    boundary: str = "per_circuit"

    def validate(self) -> None:
        if self.distance not in (3, 5):
            raise ValueError(f"Unsupported distance d={self.distance}; expected 3 or 5")
        if self.rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {self.rounds}")
        if self.logical_basis.upper() not in ("X", "Z"):
            raise ValueError(f"Invalid logical_basis '{self.logical_basis}'")
        if self.initial_logical_bit not in (0, 1):
            raise ValueError(f"Invalid initial_logical_bit {self.initial_logical_bit}")
        if self.ancilla_strategy not in ("one_per_check", "reused_basis"):
            raise ValueError(f"Invalid ancilla_strategy '{self.ancilla_strategy}'")
        if self.schedule_mode not in VALID_SCHEDULE_MODES:
            raise ValueError(f"Unsupported schedule_mode '{self.schedule_mode}'")
        if self.boundary not in VALID_BOUNDARIES:
            raise ValueError(f"Reconfiguration boundary '{self.boundary}' not permitted; allowed={VALID_BOUNDARIES}")

    def configuration_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_id": self.config_id,
            "config_version": self.config_version,
            "profile_id": f"rotated_surface_d{self.distance}",
            "distance": self.distance,
            "rounds": self.rounds,
            "logical_basis": self.logical_basis.upper(),
            "initial_logical_bit": self.initial_logical_bit,
            "ancilla_strategy": self.ancilla_strategy,
            "schedule_mode": self.schedule_mode,
            "boundary": self.boundary,
        }


def _order_stabilizers_hook_mitigated(stabs):
    """Order bulk plaquette checks with Z/N-pattern interaction order to separate horizontal/vertical hooks."""
    reordered = []
    for s in stabs:
        if len(s.data_support) == 4:
            # Canonical row-major [TL, TR, BL, BR] -> Z-order [TL, TR, BL, BR] vs swapped middle [TL, BL, TR, BR]
            a, b, c, d = s.data_support
            new_supp = (a, c, b, d) if s.basis == "X" else (a, b, c, d)
            reordered.append(type(s)(s.basis, s.check_index, new_supp, s.weight, s.coord))
        else:
            reordered.append(s)
    return tuple(reordered)


class DynamicCircuitManager:
    """Builds and safely reconfigures rotated surface-code circuits across explicit boundaries."""

    ALLOWED_CHANGE_CLASSES = ("pulse_param", "noise_param", "gate_schedule", "stabilizer_support", "topology")
    REJECTED_CHANGE_CLASSES = ("unverified_gate_replacement", "mid_round_mutation")

    def __init__(self) -> None:
        self._active_config: DynamicCircuitConfig | None = None
        self._history: List[Dict[str, object]] = []

    def classify_reconfiguration(self, new_cfg: DynamicCircuitConfig, *, change_class: str = "auto") -> str:
        if change_class != "auto":
            return change_class
        if self._active_config is None:
            return "topology"
        prev = self._active_config
        if prev.distance != new_cfg.distance or prev.ancilla_strategy != new_cfg.ancilla_strategy:
            return "topology"
        if prev.rounds != new_cfg.rounds or prev.logical_basis != new_cfg.logical_basis:
            return "stabilizer_support"
        if prev.schedule_mode != new_cfg.schedule_mode:
            return "gate_schedule"
        return "pulse_param"

    def request_reconfiguration(
        self,
        new_cfg: DynamicCircuitConfig,
        *,
        change_class: str = "auto",
        reason: str = "unspecified",
        safe_boundary: bool = True,
    ) -> Tuple[bool, BuiltSurfaceCodeCircuit | None, Dict[str, object]]:
        cls_name = self.classify_reconfiguration(new_cfg, change_class=change_class)
        prev_hash = self._active_config.configuration_hash() if self._active_config else ""
        if not safe_boundary or cls_name == "mid_round_mutation":
            rec = {"accepted": False, "change_class": "mid_round_mutation", "reason": reason, "prev_hash": prev_hash, "new_hash": ""}
            return False, None, rec
        if cls_name == "unverified_gate_replacement":
            rec = {"accepted": False, "change_class": cls_name, "reason": "unverified_gate_replacement_rejected", "prev_hash": prev_hash, "new_hash": ""}
            return False, None, rec
        built = self.build(new_cfg, allow_mid_round=False)
        rec = {
            "accepted": True,
            "change_class": cls_name,
            "reason": reason,
            "prev_hash": prev_hash,
            "new_hash": new_cfg.configuration_hash(),
            "circuit_hash": built.logical_circuit_hash,
            "requires_decoder_graph_rebuild": cls_name in ("stabilizer_support", "topology"),
        }
        return True, built, rec

    @property
    def active_config(self) -> DynamicCircuitConfig | None:
        return self._active_config

    @property
    def history(self) -> List[Dict[str, object]]:
        return list(self._history)

    def build(self, cfg: DynamicCircuitConfig, *, allow_mid_round: bool = False) -> BuiltSurfaceCodeCircuit:
        """
        Safely build/reconfigure using immutable versioned snapshots.
        If validation or circuit construction fails at any point, the previous
        active configuration and history remain completely unchanged (rollback).
        """
        prev_config = self._active_config
        prev_history_len = len(self._history)
        try:
            if allow_mid_round:
                raise ValueError("Mid-round circuit mutation is forbidden by circuit_config_v1 contract")
            cfg.validate()
            return self._build_validated(cfg)
        except Exception:
            self._active_config = prev_config
            del self._history[prev_history_len:]
            raise

    def _build_validated(self, cfg: DynamicCircuitConfig) -> BuiltSurfaceCodeCircuit:
        profile: CodeProfile = load_code_profile(cfg.distance)
        registry = StabilizerRegistry(profile)
        x_stabs = registry.x_stabilizers
        z_stabs = registry.z_stabilizers
        if cfg.schedule_mode == "hook_mitigated_order":
            x_stabs = _order_stabilizers_hook_mitigated(x_stabs)
            z_stabs = _order_stabilizers_hook_mitigated(z_stabs)

        data_reg = QuantumRegister(profile.n_data, "data")
        if cfg.ancilla_strategy == "one_per_check":
            x_anc = QuantumRegister(profile.n_x_checks, "anc_x")
            z_anc = QuantumRegister(profile.n_z_checks, "anc_z")
            qc = QuantumCircuit(data_reg, x_anc, z_anc, name=f"v4_{cfg.config_id}_d{cfg.distance}")
            x_idx = tuple(range(profile.n_data, profile.n_data + profile.n_x_checks))
            z_idx = tuple(range(profile.n_data + profile.n_x_checks, profile.n_data + profile.n_x_checks + profile.n_z_checks))
        else:
            shared = QuantumRegister(max(profile.n_x_checks, profile.n_z_checks), "anc_shared")
            x_anc = shared
            z_anc = shared
            qc = QuantumCircuit(data_reg, shared, name=f"v4_{cfg.config_id}_reuse_d{cfg.distance}")
            x_idx = tuple(range(profile.n_data, profile.n_data + profile.n_x_checks))
            z_idx = tuple(range(profile.n_data, profile.n_data + profile.n_z_checks))

        sx_cregs: List[ClassicalRegister] = []
        sz_cregs: List[ClassicalRegister] = []
        for r in range(cfg.rounds):
            sx = ClassicalRegister(profile.n_x_checks, f"sx_r{r}")
            sz = ClassicalRegister(profile.n_z_checks, f"sz_r{r}")
            qc.add_register(sx)
            qc.add_register(sz)
            sx_cregs.append(sx)
            sz_cregs.append(sz)
        final_creg = ClassicalRegister(profile.n_data, "data_final")
        qc.add_register(final_creg)

        append_state_preparation(
            qc, data_reg, profile,
            logical_basis=cfg.logical_basis,
            initial_logical_bit=cfg.initial_logical_bit,
        )
        for r in range(cfg.rounds):
            rlabel = f"r{r}"
            if cfg.schedule_mode == "interleaved_xz":
                append_z_stabilizer_extraction(qc, data_reg, z_anc, sz_cregs[r], z_stabs, reset_ancillas=True, round_label=rlabel)
                append_x_stabilizer_extraction(qc, data_reg, x_anc, sx_cregs[r], x_stabs, reset_ancillas=True, round_label=rlabel)
            else:
                append_x_stabilizer_extraction(qc, data_reg, x_anc, sx_cregs[r], x_stabs, reset_ancillas=True, round_label=rlabel)
                append_z_stabilizer_extraction(qc, data_reg, z_anc, sz_cregs[r], z_stabs, reset_ancillas=True, round_label=rlabel)
        append_final_data_measurement(qc, data_reg, final_creg, logical_basis=cfg.logical_basis)

        reg_layout = RegisterLayout(
            data_register="data",
            data_qubits=tuple(range(profile.n_data)),
            x_ancilla_register=x_anc.name,
            x_ancilla_qubits=x_idx,
            z_ancilla_register=z_anc.name,
            z_ancilla_qubits=z_idx,
            x_round_registers=tuple(c.name for c in sx_cregs),
            z_round_registers=tuple(c.name for c in sz_cregs),
            final_data_register="data_final",
            ancilla_strategy=cfg.ancilla_strategy,
        )
        spec = SurfaceCodeCircuitSpec(
            profile_id=profile.profile_id,
            distance=cfg.distance,
            rounds=cfg.rounds,
            logical_basis=cfg.logical_basis,
            initial_logical_bit=cfg.initial_logical_bit,
            ancilla_strategy=cfg.ancilla_strategy,
        )
        chash = compute_circuit_hash(qc)
        revalidated = (self._active_config is None) or (self._active_config.distance != cfg.distance)
        self._active_config = cfg
        self._history.append({
            "config_id": cfg.config_id,
            "config_version": cfg.config_version,
            "config_hash": cfg.configuration_hash(),
            "circuit_hash": chash,
            "revalidated_code_profile": revalidated,
            "schedule_mode": cfg.schedule_mode,
        })
        return BuiltSurfaceCodeCircuit(
            spec=spec,
            profile=profile,
            circuit=qc,
            register_layout=reg_layout,
            registry=registry,
            logical_circuit_hash=chash,
        )
