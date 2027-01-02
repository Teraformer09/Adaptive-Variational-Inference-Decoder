"""V4.2 unit test: PairFactorModel normalization, marginals & invalid rejection."""

from __future__ import annotations

import numpy as np
import pytest

from decoder.correlated_factor_model import PairFactorModel


def test_pair_factor_model_independent_correlated_and_composed():
    ind = PairFactorModel.independent((0, 1), 0.1, 0.2)
    pu, pv = ind.marginals()
    assert np.isclose(pu, 0.1) and np.isclose(pv, 0.2)
    assert np.all(np.isfinite(ind.log_probs()))

    corr = PairFactorModel.correlated_pair_event((0, 1), 0.05, mechanism="ZZ")
    assert np.isclose(np.sum(corr.probs), 1.0)
    assert np.isclose(corr.probs[3], 0.05) and np.isclose(corr.probs[0], 0.95)

    comp = PairFactorModel.composed_without_double_counting((0, 1), 0.02, 0.03, 0.05)
    assert np.isclose(np.sum(comp.probs), 1.0)
    assert comp.probs[3] > ind.probs[3] * 0.1

    with pytest.raises(ValueError, match="sum to 1.0"):
        PairFactorModel(pair=(0, 1), mechanism="ZZ", probs=np.array([0.5, 0.5, 0.5, 0.0]))
    with pytest.raises(ValueError, match="non-negative"):
        PairFactorModel(pair=(0, 1), mechanism="ZZ", probs=np.array([-0.1, 0.5, 0.5, 0.1]))
