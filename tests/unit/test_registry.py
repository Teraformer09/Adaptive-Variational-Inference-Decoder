"""Test discovery, marker registry, and pyproject.toml inventory validation (T37 / C92)."""

from __future__ import annotations

from pathlib import Path
import tomllib

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_MARKERS = {
    "mathematical",
    "unit",
    "integration",
    "theoretical_benchmarks",
    "system",
    "statistical",
    "performance",
    "robustness",
}


def test_pyproject_toml_valid_and_declares_v4_metadata() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.exists()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    proj = data["project"]
    assert proj["name"] == "avid-v4"
    assert proj["version"] == "4.0.0"
    assert ">=3.11" in proj["requires-python"]
    deps = " ".join(proj["dependencies"])
    for req in ("numpy", "scipy", "PyYAML", "jsonschema", "matplotlib", "qiskit", "qiskit-aer"):
        assert req in deps, f"Missing dependency {req} in pyproject.toml"


def test_pyproject_markers_match_expected_registry() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    markers = data["tool"]["pytest"]["ini_options"]["markers"]
    names = {m.split(":", 1)[0].strip() for m in markers}
    assert EXPECTED_MARKERS.issubset(names)


def test_pyproject_missing_key_guard_example() -> None:
    with pytest.raises(tomllib.TOMLDecodeError):
        tomllib.loads("[project\nname = 'broken'")
