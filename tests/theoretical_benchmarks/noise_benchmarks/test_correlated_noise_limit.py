"""T72 — Theoretical benchmark: known pair coupling strictly increases non-identity mass."""

import numpy as np
from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair


def test_correlated_noise_limit_monotonic_in_zz() -> None:
    masses = []
    for zz in (0.0, 1.0e5, 2.5e5):
        ev = execute_time_varying_pulse_pair((9, 0), drive_amp_hz=0.0, zz_hz_series=np.full(16, zz), timesteps=16)
        masses.append(float(ev.error_summary["twirled_non_identity_probability"]))
    assert masses[0] == 0.0
    assert masses[0] < masses[1] < masses[2]
