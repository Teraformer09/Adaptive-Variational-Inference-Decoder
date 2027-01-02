"""
Pulse Schedule Builder (AVID V4 — Layer 1B / WP 2).

Translates a Qiskit `QuantumCircuit` into timestamped `PulseOperationRecord`
objects with SEPARATE commanded vs. delivered parameters (distortion/drift),
explicit overlap intervals, and NO hidden fault oracle fields.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from qiskit import QuantumCircuit

from simulation.stimulus.hardware.pulse.control_channel_mapper import map_operation_to_channel
from simulation.stimulus.hardware.pulse.pulse_interface import (
    PulseOperationRecord,
    ScheduledPulseSchedule,
)

_DEFAULT_DUR = {
    "cx": 5.2e-7,
    "cz": 4.8e-7,
    "ecr": 5.6e-7,
    "h": 5.6e-8,
    "sx": 5.6e-8,
    "x": 5.6e-8,
    "y": 5.6e-8,
    "z": 1.0e-12,
    "rz": 1.0e-12,
    "id": 5.6e-8,
    "measure": 1.0e-6,
    "reset": 4.0e-7,
}


def build_pulse_schedule(
    qc: QuantumCircuit,
    *,
    circuit_version: str = "v4.0",
    seed: int = 2026,
    gain_drift_std: float = 0.04,
    phase_jitter_rad: float = 0.02,
    freq_detuning_std_hz: float = 1.5e4,
    concurrent_pair_windows: Optional[List[Tuple[int, int]]] = None,
    drive_scale: float = 1.0,
) -> ScheduledPulseSchedule:
    rng = np.random.default_rng(seed)
    qubit_clock = [0.0] * qc.num_qubits
    ops: List[PulseOperationRecord] = []
    round_idx = -1
    seq = 0

    for inst in qc.data:
        name = inst.operation.name.lower()
        if name == "barrier":
            lbl = str(getattr(inst.operation, "label", "") or "")
            if "_r" in lbl:
                try:
                    round_idx = int(lbl.split("_r")[-1])
                except ValueError:
                    pass
            # Synchronize all qubits at barriers
            tmax = max(qubit_clock) if qubit_clock else 0.0
            qubit_clock = [tmax] * qc.num_qubits
            continue

        qidxs = tuple(qc.find_bit(q).index for q in inst.qubits)
        dur = float(_DEFAULT_DUR.get(name, 5.6e-8))
        t_start = max(qubit_clock[q] for q in qidxs) if qidxs else 0.0
        t_end = t_start + dur
        for q in qidxs:
            qubit_clock[q] = t_end

        base_amp = (1.2e7 if len(qidxs) == 2 else 8.0e6) * drive_scale if name not in ("rz", "z", "id", "measure", "reset") else 0.0
        cmd = {
            "amplitude_hz": float(base_amp),
            "phase_rad": 0.0,
            "freq_hz": 4.9e9,
            "detuning_hz": 0.0,
        }
        deliv = {
            "amplitude_hz": float(max(0.0, base_amp * (1.0 + rng.normal(0.0, gain_drift_std)))),
            "phase_rad": float(rng.normal(0.0, phase_jitter_rad)),
            "freq_hz": float(4.9e9 + rng.normal(0.0, freq_detuning_std_hz)),
            "detuning_hz": float(rng.normal(0.0, freq_detuning_std_hz)),
        }
        wf = "readout_box" if name == "measure" else ("zero" if base_amp == 0.0 else "gaussian")
        ops.append(
            PulseOperationRecord(
                operation_id=f"op_{seq:05d}_{name}",
                seq_id=seq,
                round_index=round_idx,
                circuit_version=circuit_version,
                qubits=qidxs,
                channel_id=map_operation_to_channel(name, qidxs),
                gate_name=name,
                t_start_s=t_start,
                t_end_s=t_end,
                duration_s=dur,
                waveform_type=wf,
                commanded_params=cmd,
                delivered_params=deliv,
                signal_quality=float(np.clip(1.0 - abs(deliv["detuning_hz"]) / 1.0e6, 0.0, 1.0)),
            )
        )
        seq += 1

    # Compute concurrent operation overlaps using interval intersection
    with_overlaps: List[PulseOperationRecord] = []
    edge_counts: Dict[Tuple[int, int], int] = {}
    for i, op in enumerate(ops):
        conc = []
        for j, other in enumerate(ops):
            if i == j:
                continue
            if op.t_start_s < other.t_end_s and other.t_start_s < op.t_end_s:
                conc.append(other.operation_id)
        if len(op.qubits) == 2:
            edge = (min(op.qubits), max(op.qubits))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
        with_overlaps.append(
            PulseOperationRecord(
                operation_id=op.operation_id,
                seq_id=op.seq_id,
                round_index=op.round_index,
                circuit_version=op.circuit_version,
                qubits=op.qubits,
                channel_id=op.channel_id,
                gate_name=op.gate_name,
                t_start_s=op.t_start_s,
                t_end_s=op.t_end_s,
                duration_s=op.duration_s,
                waveform_type=op.waveform_type,
                commanded_params=op.commanded_params,
                delivered_params=op.delivered_params,
                concurrent_ops=tuple(conc),
                signal_quality=op.signal_quality,
                valid=op.valid,
                missing_fields=op.missing_fields,
            )
        )

    total_dur = max((o.t_end_s for o in with_overlaps), default=0.0)
    return ScheduledPulseSchedule(
        circuit_version=circuit_version,
        operations=tuple(with_overlaps),
        total_duration_s=total_dur,
        edge_overlap_counts=edge_counts,
    )
