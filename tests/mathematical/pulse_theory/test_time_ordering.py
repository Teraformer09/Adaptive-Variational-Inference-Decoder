"""T18 — Noncommuting time-ordered evolution converges under step refinement."""

import numpy as np

from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair


def test_noncommuting_time_ordering_converges() -> None:
    dur = 5.2e-7
    errs = []
    for n in (16, 32, 64):
        zz = np.linspace(1.0e5, 3.0e5, n)
        xx = np.full(n, 4.0e4)
        xz = np.linspace(1.0e4, 3.0e4, n)
        ev = execute_time_varying_pulse_pair((9, 0), duration_s=dur, drive_amp_hz=6.0e5, zz_hz_series=zz, xx_hz_series=xx, xz_hz_series=xz, timesteps=n)
        errs.append(ev.convergence_error_2x)
        assert ev.unitarity_defect < 1e-11
    # Midpoint rule exhibits monotonic error reduction as timesteps double
    assert errs[2] < errs[1] < errs[0]
