"""Environment and backend availability verification (T38)."""

from __future__ import annotations

import importlib.metadata
import platform
import sys

import pytest


def test_python_version_and_core_dependencies() -> None:
    assert sys.version_info >= (3, 11), f"Need Python >= 3.11, got {platform.python_version()}"
    versions = {}
    for pkg in ("numpy", "scipy", "PyYAML", "jsonschema", "matplotlib", "qiskit", "qiskit-aer", "pytest"):
        ver = importlib.metadata.version(pkg)
        assert len(ver) > 0
        versions[pkg] = ver
    assert versions["qiskit"].startswith("2.")
    assert versions["qiskit-aer"].startswith("0.")


def test_qiskit_pulse_not_imported_and_aer_available() -> None:
    assert "qiskit.pulse" not in sys.modules
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method="stabilizer")
    assert sim is not None


def test_unknown_package_raises_package_not_found() -> None:
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.version("nonexistent-avid-pkg-xyz-999")
