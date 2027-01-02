"""Joint Observation Aligner with Safe Fallback to Syndrome-Only (AVID V4 — Layer 2A)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from avid.layer2.observation.control_feature_extractor import extract_control_features
from avid.layer2.observation.syndrome_feature_extractor import extract_syndrome_features


@dataclass(frozen=True)
class AlignedRoundObservation:
    round_index: int
    syndrome_features: np.ndarray     # shape (6,)
    control_features: np.ndarray      # shape (5,)
    control_valid: float              # 1.0 or 0.0 (graceful fallback)
    used_mode: str                    # "joint_control_syndrome" | "syndrome_only_fallback"


def align_episode_observations(
    syndrome_dict: Dict[str, object],
    control_by_round: Optional[Dict[int, Optional[Dict[str, object]]]],
    *,
    enable_control: bool = True,
) -> List[AlignedRoundObservation]:
    rounds = int(syndrome_dict["rounds"])
    out: List[AlignedRoundObservation] = []
    for r in range(rounds):
        sf = extract_syndrome_features(syndrome_dict, round_index=r)
        ctrl = control_by_round.get(r) if (enable_control and control_by_round is not None) else None
        cf, cmask = extract_control_features(ctrl)
        mode = "joint_control_syndrome" if cmask > 0.5 else "syndrome_only_fallback"
        out.append(
            AlignedRoundObservation(
                round_index=r,
                syndrome_features=sf,
                control_features=cf,
                control_valid=cmask,
                used_mode=mode,
            )
        )
    return out
