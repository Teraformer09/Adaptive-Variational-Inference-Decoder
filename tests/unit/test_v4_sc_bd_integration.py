"""Unit tests verifying V4 default mode='SC' and integrated V3 Mode B / Mode D gating."""

from __future__ import annotations

import numpy as np

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.adaptation.v3_pair_projection import apply_sc_integrated_bd
from avid.layer2.observation.multimodal_observation import DEFAULT_OBSERVATION_MODE, build_multimodal_observation
from avid.layer2.policy.multimodal_r2d2 import MultimodalR2D2Agent
from simulation.reference.code_model.code_registry import load_code_profile


def test_v4_default_observation_mode_is_sc():
    assert DEFAULT_OBSERVATION_MODE == "SC"
    prof = load_code_profile(3)
    reg = PairEdgeRegistry.from_code_profile(prof)
    syn = {
        "sX": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "sZ": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "dX": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
        "dZ": np.zeros((4, 2, 4), dtype=np.uint8).tolist(),
    }
    obs = build_multimodal_observation(prof, reg, syn)
    assert obs.mode == "SC"
    ag = MultimodalR2D2Agent()
    assert ag.mode == "SC"


def test_integrated_mode_b_mode_d_and_sc_gated_bd():
    prof = load_code_profile(3)
    dx = np.zeros((32, 4), dtype=np.uint8)
    dz = np.zeros((32, 4), dtype=np.uint8)
    dx[:, 0] = 1  # strongly firing X-check triggers Mode D override

    res_b = apply_sc_integrated_bd(prof, dx, dz, sc_action_id=1, project_pairs_override=False)
    res_d = apply_sc_integrated_bd(prof, dx, dz, sc_action_id=0, project_pairs_override=True)
    assert res_b.selected_mode == "B" and res_b.pair_projection_edits == 0
    assert res_d.selected_mode == "D" and res_d.pair_projection_edits > 0
    assert not np.array_equal(res_b.z_llr_q7_8, res_d.z_llr_q7_8)

    # Gated B/D follows R2D2-SC action decision!
    gated_alias = apply_sc_integrated_bd(prof, dx, dz, sc_action_id=0, project_pairs_override=None)
    gated_pair = apply_sc_integrated_bd(prof, dx, dz, sc_action_id=1, project_pairs_override=None)
    assert gated_alias.selected_mode == "B" and gated_alias.pair_projection_edits == 0
    assert gated_pair.selected_mode == "D" and gated_pair.pair_projection_edits > 0
    assert np.array_equal(gated_alias.z_llr_q7_8, res_b.z_llr_q7_8)
    assert np.array_equal(gated_pair.z_llr_q7_8, res_d.z_llr_q7_8)
