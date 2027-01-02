"""
Explicit ZZ / XX / XZ Crosstalk Model (Layer 1 — WP 2.3).

Hard rule enforced: physical ZZ, XX, and XZ crosstalk strengths are NEVER
inferred from scalar ECR/CX/CZ gate error rates. Every parameter carries an
explicit provenance label.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

from simulation.stimulus.hardware.noise_models.correlated_noise_model import CorrelatedPairEvent


@dataclass(frozen=True)
class CrosstalkSpec:
    zz_rate: float = 0.0
    xx_rate: float = 0.0
    xz_rate: float = 0.0
    trigger_gate: str = "cx"
    temporal_law: str = "iid_per_gate"
    provenance_label: str = "declared_synthetic_assumption"

    def validate(self) -> None:
        if self.provenance_label in ("inferred_from_scalar_ecr", "inferred_from_scalar_cx"):
            raise ValueError("Forbidden provenance: cannot infer ZZ/XX/XZ crosstalk from scalar gate errors")
        for name, val in (("zz_rate", self.zz_rate), ("xx_rate", self.xx_rate), ("xz_rate", self.xz_rate)):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} out of bounds: {val}")


def build_crosstalk_events(
    pairs: Iterable[Tuple[int, int]],
    spec: CrosstalkSpec,
) -> List[CorrelatedPairEvent]:
    spec.validate()
    events: List[CorrelatedPairEvent] = []
    for u, v in pairs:
        for ptype, rate in (("ZZ", spec.zz_rate), ("XX", spec.xx_rate), ("XZ", spec.xz_rate)):
            if rate > 0.0:
                events.append(
                    CorrelatedPairEvent(
                        pair=(int(u), int(v)),
                        pauli_type=ptype,
                        event_rate=float(rate),
                        trigger_gate=spec.trigger_gate,
                        temporal_law=spec.temporal_law,
                        provenance_label=spec.provenance_label,
                    )
                )
    return events
