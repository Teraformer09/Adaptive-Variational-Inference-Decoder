"""Syndrome Validator (Layer 1 — WP 3.1)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from simulation.reference.code_model.code_registry import CodeProfile
from simulation.stimulus.hardware.syndrome.syndrome_reconstructor import ReconstructedShotSyndromes


def validate_reconstructed_syndromes(
    shots: Sequence[ReconstructedShotSyndromes],
    profile: CodeProfile,
    *,
    rounds: int,
) -> Dict[str, object]:
    errors: List[str] = []
    seen_ids = set()
    for s in shots:
        if s.shot_id in seen_ids:
            errors.append(f"Duplicate shot_id {s.shot_id}")
        seen_ids.add(s.shot_id)
        if s.sX.shape != (rounds, profile.n_x_checks):
            errors.append(f"shot {s.shot_id} sX shape {s.sX.shape} != {(rounds, profile.n_x_checks)}")
        if s.sZ.shape != (rounds, profile.n_z_checks):
            errors.append(f"shot {s.shot_id} sZ shape {s.sZ.shape} != {(rounds, profile.n_z_checks)}")
        if s.dX.shape != s.sX.shape or s.dZ.shape != s.sZ.shape:
            errors.append(f"shot {s.shot_id} detection event shape mismatch")
        if s.valid_flags.shape != (rounds,):
            errors.append(f"shot {s.shot_id} valid_flags shape mismatch")
        if not np.all((s.valid_flags == 0) | (s.valid_flags == 1)):
            errors.append(f"shot {s.shot_id} valid_flags contains non-binary values")
        # Check temporal XOR invariant
        if rounds > 1:
            if not np.array_equal(s.dX[1:], np.bitwise_xor(s.sX[1:], s.sX[:-1])):
                errors.append(f"shot {s.shot_id} dX temporal XOR mismatch")
            if not np.array_equal(s.dZ[1:], np.bitwise_xor(s.sZ[1:], s.sZ[:-1])):
                errors.append(f"shot {s.shot_id} dZ temporal XOR mismatch")
    return {
        "is_valid": len(errors) == 0,
        "n_shots": len(shots),
        "rounds": rounds,
        "distance": profile.distance,
        "errors": errors,
    }
