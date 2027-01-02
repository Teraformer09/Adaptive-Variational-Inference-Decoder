"""Phase 10 performance test (T102): Pulse execution latency measurement."""

from __future__ import annotations

import os
import platform
import time

import numpy as np

from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair


def test_pulse_execution_latency_recorded():
    zz = np.full(16, 1.5e5, dtype=float)
    xx = np.full(16, 2.0e4, dtype=float)
    xz = np.full(16, 1.0e4, dtype=float)
    t0 = time.perf_counter()
    ev = execute_time_varying_pulse_pair((0, 1), zz_hz_series=zz, xx_hz_series=xx, xz_hz_series=xz, timesteps=16)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"T102 pulse_16steps_ms={elapsed_ms:.3f} arch={platform.machine()} cpus={os.cpu_count()}")
    assert np.isfinite(elapsed_ms) and elapsed_ms >= 0.0
    assert ev.error_summary["average_gate_infidelity"] >= 0.0
