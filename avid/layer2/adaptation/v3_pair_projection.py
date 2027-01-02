"""Integrated V3 Mode B / Mode D Pair-Projection Module for V4 R2D2-SC (AVID V4 Frozen Baseline).

Provides:
  - Mode B (project_pairs=False): per-qubit marginal base Q7.8 LLR weights, zero pair edits
  - Mode D (project_pairs=True):  base weights + greedy pair-projection override on hottest X-check
  - Gated B/D (R2D2-SC default):  uses Mode D ONLY when R2D2-SC selects pair/decoder/reconfig
                                  actions (1, 3, 5); otherwise falls back safely to Mode B (0 edits)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from avid.layer2.adaptation.decoder_weight_mapper import probs_to_q7_8_vector
from simulation.reference.code_model.code_registry import CodeProfile

PAIR_ACTIVE_ACTION_IDS = frozenset({1, 3, 5})


@dataclass(frozen=True)
class V3BDWeightResult:
    z_llr_q7_8: np.ndarray
    x_llr_q7_8: np.ndarray
    project_pairs_used: bool
    pair_projection_edits: int
    selected_mode: str  # "B" | "D"


def compute_mode_b_base_weights(
    profile: CodeProfile,
    dx_last: np.ndarray,
    dz_last: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute label-free per-qubit marginal base Q7.8 weights (V3 Mode B)."""
    dx = np.asarray(dx_last, dtype=np.float64)
    dz = np.asarray(dz_last, dtype=np.float64)
    x_chk_rates = dx.mean(axis=0)
    z_chk_rates = dz.mean(axis=0)
    n = profile.n_data
    base_z = np.array(
        [
            float(np.clip(np.mean([x_chk_rates[c] for c, sup in enumerate(profile.code.x_check_supports) if q in sup]) * 0.5, 0.002, 0.45))
            for q in range(n)
        ],
        dtype=np.float64,
    )
    base_x = np.array(
        [
            float(np.clip(np.mean([z_chk_rates[c] for c, sup in enumerate(profile.code.z_check_supports) if q in sup]) * 0.5, 0.002, 0.45))
            for q in range(n)
        ],
        dtype=np.float64,
    )
    return probs_to_q7_8_vector(base_z), probs_to_q7_8_vector(base_x)


def apply_mode_d_pair_projection(
    profile: CodeProfile,
    base_z_q7_8: np.ndarray,
    dx_last: np.ndarray,
    *,
    project_pairs: bool = True,
    trigger_threshold: float = 0.08,
) -> Tuple[np.ndarray, int]:
    """Apply V3 Mode D pair-projection override on top of Mode B base weights."""
    q = np.asarray(base_z_q7_8, dtype=np.int32).copy()
    if not project_pairs:
        return q, 0
    dx = np.asarray(dx_last, dtype=np.float64)
    rates = dx.mean(axis=0)
    fired = int(np.argmax(rates))
    edits = 0
    if float(rates[fired]) > float(trigger_threshold):
        supp = list(profile.code.x_check_supports[fired])
        if len(supp) >= 2:
            u, v = supp[0], supp[1]
            q[u] = max(16, int(q[u] * 0.45))
            q[v] = max(16, int(q[v] * 0.45))
            edits += 2
            for other in supp[2:]:
                q[other] = min(0x3FFF, int(q[other] * 1.35))
                edits += 1
    return q, edits


def apply_sc_integrated_bd(
    profile: CodeProfile,
    dx_last: np.ndarray,
    dz_last: np.ndarray,
    *,
    sc_action_id: int,
    project_pairs_override: bool | None = None,
    trigger_threshold: float = 0.08,
) -> V3BDWeightResult:
    """Unified V4 R2D2-SC + Mode B / Mode D weight selector.

    - project_pairs_override=False -> force Mode B (0 pair edits)
    - project_pairs_override=True  -> force Mode D
    - project_pairs_override=None  -> gated by R2D2-SC action (Mode D only for actions {1, 3, 5})
    """
    base_z, base_x = compute_mode_b_base_weights(profile, dx_last, dz_last)
    if project_pairs_override is False:
        use_d = False
    elif project_pairs_override is True:
        use_d = True
    else:
        use_d = int(sc_action_id) in PAIR_ACTIVE_ACTION_IDS

    z_out, edits = apply_mode_d_pair_projection(
        profile,
        base_z,
        dx_last,
        project_pairs=use_d,
        trigger_threshold=trigger_threshold,
    )
    return V3BDWeightResult(
        z_llr_q7_8=z_out,
        x_llr_q7_8=base_x,
        project_pairs_used=use_d,
        pair_projection_edits=edits,
        selected_mode="D" if use_d else "B",
    )
