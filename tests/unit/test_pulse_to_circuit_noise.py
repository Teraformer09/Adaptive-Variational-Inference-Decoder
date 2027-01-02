"""V4.2 unit test: Circuit pulse scheduler & pulse-to-circuit noise conversion."""

from __future__ import annotations

import numpy as np
import pytest

from simulation.stimulus.hardware.pulse.circuit_pulse_scheduler import build_circuit_pulse_schedule
from simulation.stimulus.hardware.pulse.pulse_to_circuit_noise import unitary_to_circuit_local_noise


def test_pulse_scheduler_and_noise_model_distinction():
    ops = [
        {"op_id": "g0", "gate_name": "cx", "qubits": (0, 1), "start_s": 0.0, "duration_s": 5e-7, "round_index": 0},
        {"op_id": "g1", "gate_name": "cx", "qubits": (2, 3), "start_s": 1e-7, "duration_s": 5e-7, "round_index": 0},
    ]
    sched = build_circuit_pulse_schedule(ops, connectivity=[(0, 1), (1, 2), (2, 3)])
    assert len(sched) == 2
    assert "g1" in sched[0].overlapping_op_ids
    assert 2 in sched[0].spectators

    # Same-qubit overlap rejected
    bad_ops = [
        {"op_id": "a", "gate_name": "cx", "qubits": (0, 1), "start_s": 0.0, "duration_s": 5e-7},
        {"op_id": "b", "gate_name": "x", "qubits": (1,), "start_s": 2e-7, "duration_s": 1e-7},
    ]
    with pytest.raises(ValueError, match="Schedule conflict"):
        build_circuit_pulse_schedule(bad_ops, reject_same_qubit_overlap=True)

    # Coherent vs Pauli-twirled explicitly tagged separately
    ideal = np.eye(4, dtype=np.complex128)
    theta = 0.2
    actual = np.diag(np.exp(-1j * theta * np.array([1.0, -1.0, -1.0, 1.0])))
    ev_coh = unitary_to_circuit_local_noise(sched[0], actual, ideal, mode="coherent_unitary")
    ev_tw = unitary_to_circuit_local_noise(sched[0], actual, ideal, mode="pauli_twirled_approximation")
    assert ev_coh.model_class == "coherent_unitary" and ev_coh.pauli_probabilities == {}
    assert ev_tw.model_class == "pauli_twirled_approximation"
    assert np.isclose(sum(ev_tw.pauli_probabilities.values()), 1.0, atol=1e-9)
