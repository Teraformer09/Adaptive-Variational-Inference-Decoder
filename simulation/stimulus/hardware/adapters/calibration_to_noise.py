"""Calibration-to-Noise Adapter Re-export (Layer 1 — WP 3.2)."""

from __future__ import annotations

from simulation.stimulus.hardware.noise_models.calibration_noise_builder import (
    BuiltNoiseModel,
    build_noise_model_from_calibration,
)

__all__ = ["BuiltNoiseModel", "build_noise_model_from_calibration"]
