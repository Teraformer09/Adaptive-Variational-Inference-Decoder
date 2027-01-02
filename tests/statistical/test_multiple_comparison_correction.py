"""Phase 10 statistical test (T99): Holm-Bonferroni adjusted p-values."""

from __future__ import annotations

from experiments.evaluation.statistical_analysis import holm_bonferroni


def test_holm_bonferroni_exact_reference():
    raw = [0.01, 0.04, 0.03, 0.20]
    adj = holm_bonferroni(raw)
    # Sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.09 (monotone max), 0.20*1=0.20
    assert abs(adj[0] - 0.04) < 1e-12
    assert abs(adj[2] - 0.09) < 1e-12
    assert abs(adj[1] - 0.09) < 1e-12
    assert abs(adj[3] - 0.20) < 1e-12
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert holm_bonferroni([]) == []
