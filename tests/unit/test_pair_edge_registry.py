"""V4.2 unit test: PairEdgeRegistry topology, uniqueness & invalid edge rejection."""

from __future__ import annotations

import pytest

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from simulation.reference.code_model.code_registry import load_code_profile


def test_pair_edge_registry_d3_and_d5_distinct_topologies():
    p3 = load_code_profile(3)
    p5 = load_code_profile(5)
    r3 = PairEdgeRegistry.from_code_profile(p3)
    r5 = PairEdgeRegistry.from_code_profile(p5)
    assert len(r3) > 0 and len(r5) > len(r3)
    assert r3.registry_hash != r5.registry_hash
    # Canonical ordering & reversible lookups
    for e in r3.entries:
        u, v = e.pair
        assert u < v
        assert r3.pair_to_id(u, v) == e.edge_id
        assert r3.pair_to_id(v, u) == e.edge_id
        assert r3.id_to_pair(e.edge_id) == (u, v)


def test_pair_edge_registry_rejects_self_duplicate_and_oob():
    with pytest.raises(ValueError, match="Self-edge"):
        PairEdgeRegistry(distance=3, n_data=9, profile_hash="abc12345", edges=[(1, 1)])
    with pytest.raises(ValueError, match="Duplicate"):
        PairEdgeRegistry(distance=3, n_data=9, profile_hash="abc12345", edges=[(0, 1), (1, 0)])
    with pytest.raises(ValueError, match="out of range"):
        PairEdgeRegistry(distance=3, n_data=9, profile_hash="abc12345", edges=[(0, 9)])
