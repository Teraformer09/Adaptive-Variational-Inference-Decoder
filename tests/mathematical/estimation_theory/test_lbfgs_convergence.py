"""T29 — Bounded L-BFGS-B converges to known optimum and respects box bounds."""

import numpy as np

from avid.layer2.estimation.lbfgs_optimizer import optimize_bounded_lbfgs


def test_lbfgs_converges_and_respects_bounds() -> None:
    target = np.array([0.07, 0.02])
    sol, val = optimize_bounded_lbfgs(lambda x: float(np.sum((x - target) ** 2)), np.array([0.2, 0.2]))
    assert np.allclose(sol, target, atol=1e-5)
    assert val < 1e-9

    # Target outside bounds must clamp cleanly to upper bound 0.49
    sol_hi, _ = optimize_bounded_lbfgs(lambda x: float(np.sum((x - np.array([0.9, -0.5])) ** 2)), np.array([0.1, 0.1]))
    assert np.allclose(sol_hi, np.array([0.49, 1e-5]), atol=1e-6)
