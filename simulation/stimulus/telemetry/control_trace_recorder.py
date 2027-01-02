"""Control Trace Recorder (Output A — commanded & delivered; NO fault oracle)."""

from __future__ import annotations

from typing import Dict, List

from simulation.stimulus.hardware.pulse.pulse_interface import ScheduledPulseSchedule


class ControlTraceRecorder:
    def __init__(self) -> None:
        self._records: List[Dict[str, object]] = []

    def record_schedule(self, schedule: ScheduledPulseSchedule) -> None:
        for op in schedule.operations:
            self._records.append(op.to_dict())

    @property
    def records(self) -> List[Dict[str, object]]:
        return list(self._records)

    def summarize_by_round(self) -> Dict[int, Dict[str, object]]:
        by_r: Dict[int, List[Dict[str, object]]] = {}
        for rec in self._records:
            by_r.setdefault(int(rec["round_index"]), []).append(rec)
        summary: Dict[int, Dict[str, object]] = {}
        for r, items in sorted(by_r.items()):
            n_ops = len(items)
            n_2q = sum(1 for x in items if len(x["qubits"]) == 2)
            n_overlap = sum(1 for x in items if len(x["concurrent_ops"]) > 0)
            ratios = [
                (x["delivered_params"]["amplitude_hz"] / x["commanded_params"]["amplitude_hz"])
                for x in items
                if x["commanded_params"]["amplitude_hz"] > 0.0
            ]
            summary[r] = {
                "n_ops": n_ops,
                "n_2q_ops": n_2q,
                "n_overlapping_ops": n_overlap,
                "mean_duration_s": sum(x["duration_s"] for x in items) / max(n_ops, 1),
                "mean_delivered_cmd_ratio": sum(ratios) / max(len(ratios), 1),
                "t_start_s": min(x["t_start_s"] for x in items),
                "t_end_s": max(x["t_end_s"] for x in items),
            }
        return summary
