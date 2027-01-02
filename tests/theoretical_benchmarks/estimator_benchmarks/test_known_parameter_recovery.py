"""T79 — Theoretical benchmark: estimator recovers known synthetic Bernoulli parameter."""

import numpy as np

from avid.layer2.estimation.lbfgs_optimizer import optimize_bounded_lbfgs


def test_known_parameter_recovery_bernoulli_mle() -> None:
    rng = np.random.default_rng(2027)
    p_true = 0.08
    samples = rng.binomial(1, p_true, size=2000)
    p_emp = float(samples.mean())
    sol, _ = optimize_bounded_lbfgs(lambda x: float((x[0] - p_emp) ** 2), np.array([0.2]))
    assert abs(float(sol[0]) - p_true) < 0.02
