"""Public Calibration Adapter Entry Point (Layer 1 — WP 1.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from simulation.stimulus.hardware.calibration.calibration_normalizer import normalize_calibration
from simulation.stimulus.hardware.calibration.calibration_snapshot import HardwareCalibration
from simulation.stimulus.hardware.calibration.ibm_calibration_reader import read_from_ibm_backend


def load_calibration_from_dict(raw: Dict[str, Any]) -> HardwareCalibration:
    return normalize_calibration(raw)


def load_calibration_from_json(path: str | Path) -> HardwareCalibration:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return normalize_calibration(raw)


def load_calibration_from_ibm_backend(backend: Any) -> HardwareCalibration:
    raw = read_from_ibm_backend(backend)
    return normalize_calibration(raw)
