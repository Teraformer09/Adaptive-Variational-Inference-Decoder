"""T78 — Theoretical benchmark: pulse discretization error shrinks monotonically vs fine reference."""

import numpy as np

from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair


def test_pulse_discretisation_convergence_vs_fine_ref() -> None:
    dur = 5.2e-7
    n_ref = 128
    ref = execute_time_varying_pulse_pair(
        (0, 1), duration_s=dur, drive_amp_hz=5e5,
        zz_hz_series=np.linspace(1e5, 3e5, n_ref),
        xx_hz_series=np.full(n_ref, 4e4),
        timesteps=n_ref,
    ).unitary
    errs = []
    for n in (8, 16, 32):
        u = execute_time_varying_pulse_pair(
            (0, 1), duration_s=dur, drive_amp_hz=5e5,
            zz_hz_series=np.linspace(1e5, 3e5, n),
            xx_hz_series=np.full(n, 4e4),
            timesteps=n,
        ).unitary
        errs.append(float(np.linalg.norm(u - ref, ord="fro")))
    assert errs[2] < errs[1] < errs[0]
