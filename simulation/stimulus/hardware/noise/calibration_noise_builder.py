"""Re-export of canonical calibration-to-noise builder (zero duplication)."""

from simulation.stimulus.hardware.noise_models.calibration_noise_builder import (
    BuiltNoiseModel,
    build_noise_model_from_calibration,
)

__all__ = ["BuiltNoiseModel", "build_noise_model_from_calibration"]
