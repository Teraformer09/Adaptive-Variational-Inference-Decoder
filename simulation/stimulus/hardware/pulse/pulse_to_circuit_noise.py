"""Pulse-Evolution to Circuit-Local Noise Approximation (AVID V4.2).

Clearly separates exact coherent Hamiltonian deviations from Pauli-twirled
stochastic approximations so a twirled Pauli approximation is never misrepresented
as an exact coherent model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from simulation.stimulus.hardware.pulse.circuit_pulse_scheduler import ScheduledPulseOp
from simulation.stimulus.hardware.pulse_physics.coherent_error_model import pauli_twirl_channel_2q


@dataclass(frozen=True)
class CircuitLocalNoiseEvent:
    op_id: str
    qubits: Tuple[int, int]
    mechanism: str                  # "ZZ" | "XX" | "XZ" | "spectator"
    model_class: str                # "coherent_unitary" | "pauli_twirled_approximation"
    approximation_method: str
    pauli_probabilities: Dict[str, float]
    infidelity: float
    calibration_provenance: str
    spectators: Tuple[int, ...]


def unitary_to_circuit_local_noise(
    op: ScheduledPulseOp,
    actual_unitary: np.ndarray,
    ideal_unitary: np.ndarray,
    *,
    mechanism: str = "ZZ",
    mode: str = "pauli_twirled_approximation",
    calibration_provenance: str = "simulated_fixture",
) -> CircuitLocalNoiseEvent:
    if mode not in ("coherent_unitary", "pauli_twirled_approximation"):
        raise ValueError(f"Unsupported noise conversion mode {mode!r}")
    if len(op.qubits) != 2:
        raise ValueError(f"Expected 2-qubit operation for pair conversion, got qubits={op.qubits}")
    u_err = np.asarray(ideal_unitary, dtype=np.complex128).conj().T @ np.asarray(actual_unitary, dtype=np.complex128)
    dim = u_err.shape[0]
    if u_err.shape != (4, 4):
        raise ValueError(f"Expected 4x4 two-qubit error unitary, got {u_err.shape}")
    tr_val = abs(np.trace(u_err)) / float(dim)
    ent_fid = float(np.clip(tr_val * tr_val, 0.0, 1.0))
    infid = float(np.clip((dim / (dim + 1.0)) * (1.0 - ent_fid), 0.0, 1.0))

    if mode == "coherent_unitary":
        return CircuitLocalNoiseEvent(
            op_id=op.op_id,
            qubits=(min(op.qubits[0], op.qubits[1]), max(op.qubits[0], op.qubits[1])),
            mechanism=mechanism,
            model_class="coherent_unitary",
            approximation_method="none_exact_error_unitary",
            pauli_probabilities={},
            infidelity=infid,
            calibration_provenance=calibration_provenance,
            spectators=op.spectators,
        )

    labels, probs = pauli_twirl_channel_2q(u_err)
    pmap = {str(l): float(p) for l, p in zip(labels, probs) if float(p) >= 0.0}
    return CircuitLocalNoiseEvent(
        op_id=op.op_id,
        qubits=(min(op.qubits[0], op.qubits[1]), max(op.qubits[0], op.qubits[1])),
        mechanism=mechanism,
        model_class="pauli_twirled_approximation",
        approximation_method="pauli_twirl_diagonal_ptm",
        pauli_probabilities=pmap,
        infidelity=infid,
        calibration_provenance=calibration_provenance,
        spectators=op.spectators,
    )
