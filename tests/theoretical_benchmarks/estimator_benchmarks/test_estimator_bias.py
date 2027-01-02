"""T82 — Theoretical benchmark: estimator bias decreases as window size grows."""

import numpy as np

from avid.layer2.estimation.lbfgs_optimizer import optimize_bounded_lbfgs


def test_estimator_mse_decreases_with_larger_window() -> None:
    rng = np.random.default_rng(2027)
    p_true = 0.08
    prior = 0.25
    mses = []
    for n in (20, 400):
        errs = []
        for _ in range(80):
            p_obs = float(rng.binomial(n, p_true) / n)
            sol, _ = optimize_bounded_lbfgs(
                lambda x: float((x[0] - p_obs) ** 2 + (1.0 / n) * (x[0] - prior) ** 2),
                np.array([prior]),
            )
            errs.append((float(sol[0]) - p_true) ** 2)
        mses.append(float(np.mean(errs)))
    assert mses[1] < mses[0]
