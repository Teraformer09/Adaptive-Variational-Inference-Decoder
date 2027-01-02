"""V4.2 unit test: CorrelatedFactorGraph construction for d=3 and d=5."""

from __future__ import annotations

import numpy as np
import pytest

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from decoder.correlated_factor_graph import CorrelatedFactorGraph
from simulation.reference.code_model.code_registry import load_code_profile


def test_correlated_factor_graph_d3_and_d5():
    for d in (3, 5):
        prof = load_code_profile(d)
        reg = PairEdgeRegistry.from_code_profile(prof)
        pair0 = reg.pairs[0]
        g = CorrelatedFactorGraph.build(
            channel="Z",
            H=prof.code.Hx,
            registry=reg,
            single_probs=np.full(prof.n_data, 0.01),
            pair_probs={pair0: 0.05},
            mechanism="ZZ",
        )
        assert g.n_vars == prof.n_data
        assert len(g.pair_factors) == 1
        assert len(g.var_to_pairs[pair0[0]]) == 1
        assert len(g.var_to_pairs[pair0[1]]) == 1
        assert len(g.graph_hash) == 64

    # Invalid pair rejected
    p3 = load_code_profile(3)
    r3 = PairEdgeRegistry.from_code_profile(p3)
    with pytest.raises(ValueError, match="not registered"):
        CorrelatedFactorGraph.build(
            channel="Z", H=p3.code.Hx, registry=r3,
            single_probs=np.full(9, 0.01), pair_probs={(0, 8): 0.05}, mechanism="ZZ",
        )
