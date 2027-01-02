"""Experiment Manifest Builder (Layer 1 — WP 2.5)."""

from __future__ import annotations

import platform
import subprocess
from typing import Any, Dict, List

from simulation.stimulus.hardware.backends.backend_interface import ExecutionResult


def _safe_git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _software_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {"python": platform.python_version()}
    for pkg in ("numpy", "scipy", "qiskit", "qiskit_aer", "qiskit_ibm_runtime"):
        try:
            m = __import__(pkg)
            versions[pkg] = str(getattr(m, "__version__", "installed"))
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def build_experiment_manifest(
    *,
    experiment_id: str,
    circuit_manifest: Dict[str, Any],
    hardware_manifest: Dict[str, Any],
    execution_results: List[ExecutionResult],
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    return {
        "manifest_type": "experiment_manifest_v1",
        "experiment_id": experiment_id,
        "source_git_sha": _safe_git_sha(),
        "software_versions": _software_versions(),
        "circuit_manifest": circuit_manifest,
        "hardware_manifest": hardware_manifest,
        "execution_results": [r.to_dict() for r in execution_results],
        "extra": extra or {},
    }
