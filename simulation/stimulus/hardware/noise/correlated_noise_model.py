"""Re-export of canonical non-factorized correlated pair noise model (zero duplication)."""

from simulation.stimulus.hardware.noise_models.correlated_noise_model import (
    CorrelatedPairEvent,
    attach_correlated_events,
)

__all__ = ["CorrelatedPairEvent", "attach_correlated_events"]
