"""T25 — Spatial ZZ/XX/XZ crosstalk correlations constrained to code connectivity graph."""

import numpy as np

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.noise.spatial_correlated_generator import generate_sparse_coupling_trajectories
from simulation.stimulus.hardware.noise.spectator_crosstalk import find_spectator_edges


def test_sparse_crosstalk_respects_graph_and_spectators() -> None:
    p = load_code_profile(3)
    tr = generate_sparse_coupling_trajectories(p.code.zz_edges, n_steps=64, active_k=4, seed=2027)
    allowed = {(min(a, b), max(a, b)) for a, b in p.code.zz_edges}
    assert set(tr.edges).issubset(allowed)
    assert tr.zz_hz.shape == (4, 64)
    assert np.all(tr.zz_hz >= 0.0)

    specs = find_spectator_edges({4}, p.code.zz_edges)
    # Center qubit 4 on 3x3 grid touches 1, 3, 5, 7
    assert specs == [(1, 4), (3, 4), (4, 5), (4, 7)]
