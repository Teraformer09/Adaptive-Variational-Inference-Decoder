"""WP 1.3 / Gate G3 — Topology Mapping Tests (d=3 & shared mapper)."""

from __future__ import annotations

from pathlib import Path

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.calibration.calibration_adapter import load_calibration_from_json
from simulation.stimulus.hardware.topology.coupling_graph import build_coupling_graph
from simulation.stimulus.hardware.topology.qubit_layout_mapper import map_code_to_topology

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_D3 = REPO_ROOT / "datasets/hardware/calibration_snapshots/synthetic_sherbrooke_d3_fixture.json"


def test_d3_topology_mapping_valid_and_deterministic() -> None:
    profile = load_code_profile(3)
    cal = load_calibration_from_json(FIXTURE_D3)
    graph = build_coupling_graph(cal)

    layout_a = map_code_to_topology(profile, graph, ancilla_strategy="one_per_check")
    layout_b = map_code_to_topology(profile, graph, ancilla_strategy="one_per_check")
    assert layout_a.is_valid is True
    assert layout_a.illegal_edges == ()
    assert len(layout_a.data_map) == 9
    assert len(layout_a.x_ancilla_map) == 4
    assert len(layout_a.z_ancilla_map) == 4
    assert layout_a.layout_hash == layout_b.layout_hash


def test_d3_topology_mapping_reports_infeasible_candidate() -> None:
    profile = load_code_profile(3)
    cal = load_calibration_from_json(FIXTURE_D3)
    graph = build_coupling_graph(cal)
    # Deliberately reversed layout breaks ancilla-data adjacency
    bad_cand = list(reversed(range(17)))
    layout = map_code_to_topology(profile, graph, candidate_layouts=[bad_cand])
    assert layout.is_valid is False
    assert len(layout.illegal_edges) > 0
    assert len(layout.rejected_candidates) == 1
