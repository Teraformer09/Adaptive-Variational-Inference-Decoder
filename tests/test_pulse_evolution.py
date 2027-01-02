"""V4 Test — Time-varying pulse waveform & Hamiltonian evolution (E2)."""

import numpy as np

from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair
from simulation.stimulus.hardware.pulse.pulse_schedule_builder import build_pulse_schedule
from simulation.stimulus.hardware.pulse.waveform_generator import sample_waveform
from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig, DynamicCircuitManager


def test_waveform_schedule_and_tv_hamiltonian_invariants() -> None:
    t, w = sample_waveform("drag", 5.2e-7, 1.0e6, n_samples=20, drag_beta=0.1)
    assert len(t) == 20 and np.max(np.abs(w)) > 0.0

    built = DynamicCircuitManager().build(DynamicCircuitConfig("p1", "1.0", distance=3, rounds=2))
    sched = build_pulse_schedule(built.circuit, seed=2026)
    assert len(sched.operations) > 0
    assert sched.total_duration_s > 0.0
    # Commanded and delivered params must remain separate fields
    assert "commanded_params" in sched.operations[0].to_dict()
    assert "delivered_params" in sched.operations[0].to_dict()

    n = 20
    zeros = np.zeros(n)
    ev0 = execute_time_varying_pulse_pair((9, 0), zz_hz_series=zeros, xx_hz_series=zeros, xz_hz_series=zeros, timesteps=n)
    assert ev0.error_summary["average_gate_infidelity"] < 1e-12

    ev1 = execute_time_varying_pulse_pair(
        (9, 0),
        zz_hz_series=np.linspace(1e5, 3e5, n),
        xx_hz_series=np.full(n, 3e4),
        xz_hz_series=np.full(n, 1.5e4),
        timesteps=n,
    )
    assert ev1.unitarity_defect < 1e-11
    assert ev1.trace_defect < 1e-11
    assert ev1.convergence_error_2x < 1e-2
    assert ev1.error_summary["average_gate_infidelity"] > 0.0
