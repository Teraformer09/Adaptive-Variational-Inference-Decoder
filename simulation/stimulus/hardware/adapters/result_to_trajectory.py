"""
Result-to-SyndromeTrajectory Adapter with Strict Truth Separation (Layer 1 — WP 3.2).

Separates observed syndrome streams (`sX`, `sZ`, `dX`, `dZ`, `valid_flags`) from
optional simulation ground-truth sidecars (`truth_sidecar`), preserving full
correlation metadata and execution-class provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Optional

import numpy as np

from simulation.reference.code_model.code_registry import CodeProfile
from simulation.stimulus.hardware.backends.backend_interface import ExecutionResult
from simulation.stimulus.hardware.syndrome.syndrome_reconstructor import (
    ReconstructedShotSyndromes,
    reconstruct_syndromes_from_counts,
)
from simulation.stimulus.hardware.syndrome.syndrome_validator import validate_reconstructed_syndromes


@dataclass(frozen=True)
class SyndromeTrajectory:
    trajectory_id: str
    profile_id: str
    distance: int
    n_x_checks: int
    n_z_checks: int
    rounds: int
    logical_basis: str
    execution_class: str
    backend_name: str
    circuit_hash: str
    calibration_snapshot_hash: str
    # Observed inference-safe arrays ONLY (no hidden fault truth):
    shot_ids: np.ndarray            # (n_shots,)
    round_ids: np.ndarray           # (n_shots, rounds)
    sX: np.ndarray                  # (n_shots, rounds, n_x_checks), uint8
    sZ: np.ndarray                  # (n_shots, rounds, n_z_checks), uint8
    dX: np.ndarray                  # (n_shots, rounds, n_x_checks), uint8
    dZ: np.ndarray                  # (n_shots, rounds, n_z_checks), uint8
    valid_flags: np.ndarray         # (n_shots, rounds), uint8
    noise_metadata: Dict[str, Any]
    # Strictly separated ground-truth sidecar (None for real QPU hardware shots):
    truth_sidecar: Optional[Dict[str, Any]]
    trajectory_hash: str

    def to_inference_dict(self) -> Dict[str, Any]:
        """Serialize ONLY non-leaky observed values for decoder/controller ingress."""
        return {
            "trajectory_id": self.trajectory_id,
            "profile_id": self.profile_id,
            "distance": self.distance,
            "n_x_checks": self.n_x_checks,
            "n_z_checks": self.n_z_checks,
            "rounds": self.rounds,
            "logical_basis": self.logical_basis,
            "execution_class": self.execution_class,
            "backend_name": self.backend_name,
            "circuit_hash": self.circuit_hash,
            "calibration_snapshot_hash": self.calibration_snapshot_hash,
            "shot_ids": self.shot_ids.tolist(),
            "round_ids": self.round_ids.tolist(),
            "sX": self.sX.tolist(),
            "sZ": self.sZ.tolist(),
            "dX": self.dX.tolist(),
            "dZ": self.dZ.tolist(),
            "valid_flags": self.valid_flags.tolist(),
            "noise_metadata": self.noise_metadata,
            "trajectory_hash": self.trajectory_hash,
        }

    def to_truth_sidecar_dict(self) -> Optional[Dict[str, Any]]:
        return self.truth_sidecar


def _compute_trajectory_hash(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def execution_result_to_trajectory(
    result: ExecutionResult,
    profile: CodeProfile,
    *,
    trajectory_id: str,
    rounds: int,
    logical_basis: str = "Z",
    calibration_snapshot_hash: str = "",
    noise_metadata: Optional[Dict[str, Any]] = None,
    injected_faults: Optional[List[Dict[str, Any]]] = None,
) -> SyndromeTrajectory:
    if result.status != "PASS" or not result.raw_counts:
        raise ValueError(
            f"Cannot build SyndromeTrajectory from non-PASS or empty result (status={result.status})"
        )
    shots: List[ReconstructedShotSyndromes] = reconstruct_syndromes_from_counts(
        result.raw_counts, profile, rounds=rounds, logical_basis=logical_basis, include_final_data=True
    )
    val = validate_reconstructed_syndromes(shots, profile, rounds=rounds)
    if not val["is_valid"]:
        raise ValueError(f"Reconstructed syndromes failed validation: {val['errors']}")

    shot_ids = np.array([s.shot_id for s in shots], dtype=np.int64)
    round_ids = np.stack([s.round_ids for s in shots], axis=0)
    sx = np.stack([s.sX for s in shots], axis=0)
    sz = np.stack([s.sZ for s in shots], axis=0)
    dx = np.stack([s.dX for s in shots], axis=0)
    dz = np.stack([s.dZ for s in shots], axis=0)
    vf = np.stack([s.valid_flags for s in shots], axis=0)

    truth_sidecar: Optional[Dict[str, Any]] = None
    if result.execution_class != "hardware":
        truth_sidecar = {
            "trajectory_id": trajectory_id,
            "truth_source": "simulation_measurement_and_injected_faults",
            "logical_outcomes": [s.logical_outcome for s in shots],
            "injected_faults": injected_faults or [],
        }

    obs_core = {
        "trajectory_id": trajectory_id,
        "profile_id": profile.profile_id,
        "distance": profile.distance,
        "rounds": rounds,
        "execution_class": result.execution_class,
        "circuit_hash": result.circuit_hash,
        "sX": sx.tolist(),
        "sZ": sz.tolist(),
        "valid_flags": vf.tolist(),
    }
    return SyndromeTrajectory(
        trajectory_id=trajectory_id,
        profile_id=profile.profile_id,
        distance=profile.distance,
        n_x_checks=profile.n_x_checks,
        n_z_checks=profile.n_z_checks,
        rounds=rounds,
        logical_basis=logical_basis.upper(),
        execution_class=result.execution_class,
        backend_name=result.backend_name,
        circuit_hash=result.circuit_hash,
        calibration_snapshot_hash=calibration_snapshot_hash,
        shot_ids=shot_ids,
        round_ids=round_ids,
        sX=sx,
        sZ=sz,
        dX=dx,
        dZ=dz,
        valid_flags=vf,
        noise_metadata=dict(noise_metadata or {}),
        truth_sidecar=truth_sidecar,
        trajectory_hash=_compute_trajectory_hash(obs_core),
    )
