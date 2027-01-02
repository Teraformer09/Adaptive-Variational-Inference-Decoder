"""Syndrome Reconstructor (Layer 1 — WP 3.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from simulation.reference.code_model.code_registry import CodeProfile
from simulation.stimulus.hardware.syndrome.detection_event_builder import compute_detection_events
from simulation.stimulus.hardware.syndrome.measurement_decoder import (
    DecodedShotRecord,
    decode_execution_counts,
)
from simulation.stimulus.hardware.syndrome.round_aligner import align_rounds


@dataclass(frozen=True)
class ReconstructedShotSyndromes:
    shot_id: int
    round_ids: np.ndarray          # (rounds,)
    sX: np.ndarray                 # (rounds, n_x_checks), uint8
    sZ: np.ndarray                 # (rounds, n_z_checks), uint8
    dX: np.ndarray                 # (rounds, n_x_checks), uint8
    dZ: np.ndarray                 # (rounds, n_z_checks), uint8
    valid_flags: np.ndarray        # (rounds,), uint8 (1=valid, 0=dropout/invalid)
    logical_outcome: int | None
    final_basis_stabilizers: np.ndarray | None


def reconstruct_syndromes_from_counts(
    raw_counts: Dict[str, int],
    profile: CodeProfile,
    *,
    rounds: int,
    logical_basis: str = "Z",
    include_final_data: bool = True,
) -> List[ReconstructedShotSyndromes]:
    decoded: List[DecodedShotRecord] = decode_execution_counts(
        raw_counts,
        profile,
        rounds=rounds,
        logical_basis=logical_basis,
        include_final_data=include_final_data,
    )
    round_ids = align_rounds(range(rounds), expected_rounds=rounds)
    valid = np.ones(rounds, dtype=np.uint8)
    out: List[ReconstructedShotSyndromes] = []
    for rec in decoded:
        out.append(
            ReconstructedShotSyndromes(
                shot_id=rec.shot_id,
                round_ids=round_ids.copy(),
                sX=rec.sX_rounds,
                sZ=rec.sZ_rounds,
                dX=compute_detection_events(rec.sX_rounds),
                dZ=compute_detection_events(rec.sZ_rounds),
                valid_flags=valid.copy(),
                logical_outcome=rec.logical_outcome,
                final_basis_stabilizers=rec.final_basis_stabilizers,
            )
        )
    return out
