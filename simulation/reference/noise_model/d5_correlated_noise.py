"""Provisional distance-5 correlated-noise model.

Fault signatures are generated from the actual d=5 parity-check matrix.
Default probabilities are provisional integration parameters, not calibrated
physical estimates.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from simulation.reference.code_model.css_code_builder import build_rotated_d5_code


@dataclass(frozen=True)
class D5FaultEvent:
    event_id: int
    name: str
    category: str
    qubits: Tuple[int, ...]
    signature_bits: Tuple[int, ...]
    signature_mask: int
    default_prob: float


def build_d5_correlated_noise_model(
    basis: str = "X",
    single_qubit_prob: float = 0.012,
) -> dict:
    if basis not in ("X", "Z"):
        raise ValueError("basis must be 'X' or 'Z'")
    if not 0.0 < single_qubit_prob < 0.5:
        raise ValueError("single_qubit_prob must be between 0 and 0.5")

    code = build_rotated_d5_code()
    H = np.asarray(code.Hx if basis == "X" else code.Hz, dtype=np.uint8)

    events = []
    for q in range(H.shape[1]):
        bits = tuple(int(x) for x in H[:, q])
        mask = sum(bit << i for i, bit in enumerate(bits))
        events.append(
            D5FaultEvent(
                event_id=q,
                name=f"{'Z' if basis == 'X' else 'X'}_{q}",
                category="single_qubit",
                qubits=(q,),
                signature_bits=bits,
                signature_mask=mask,
                default_prob=single_qubit_prob,
            )
        )

    return {
        "code": code,
        "basis": basis,
        "syndrome_width": H.shape[0],
        "n_qubits": H.shape[1],
        "events": tuple(events),
        "probabilities_calibrated": False,
    }
