"""T57 — Integration: pulse schedule -> coherent TV evolution -> twirled noise (no double counting)."""

import numpy as np

from simulation.stimulus.hardware.noise.stochastic_fault_injector import filter_and_validate_events
from simulation.stimulus.hardware.noise_models.correlated_noise_model import CorrelatedPairEvent
from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair


def test_pulse_to_noise_twirl_passes_double_count_guard() -> None:
    ev = execute_time_varying_pulse_pair((9, 0), zz_hz_series=np.full(16, 2.0e5), timesteps=16)
    tw_events = [
        CorrelatedPairEvent((9, 0), str(lbl), float(p), "cx", "ar1", "pulse_hamiltonian_twirl")
        for lbl, p in zip(ev.error_summary["twirled_pauli_labels"], ev.error_summary["twirled_pauli_probabilities"])
        if lbl != "II" and float(p) > 1e-7
    ]
    assert len(tw_events) > 0
    ok = filter_and_validate_events(tw_events, allowed_edges={(9, 0)}, coherent_owned_edges={(9, 0)})
    assert len(ok) == len(tw_events)
