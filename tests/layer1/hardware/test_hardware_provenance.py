"""WP 2.5 / Gate G5 — Provenance Writer & Secret Redaction Tests."""

from __future__ import annotations

import json
from pathlib import Path

from simulation.stimulus.hardware.manifests.provenance_writer import (
    redact_secrets,
    write_manifest_json,
)


def test_provenance_writer_redacts_secrets_and_returns_sha256(tmp_path: Path) -> None:
    payload = {
        "experiment_id": "test",
        "api_token": "super_secret_123",
        "nested": {"ibm_secret_key": "xyz", "safe": 42},
    }
    red = redact_secrets(payload)
    assert red["api_token"] == "[REDACTED]"
    assert red["nested"]["ibm_secret_key"] == "[REDACTED]"
    assert red["nested"]["safe"] == 42

    out = tmp_path / "manifest.json"
    sha = write_manifest_json(out, payload)
    assert len(sha) == 64
    loaded = json.loads(out.read_text())
    assert loaded["api_token"] == "[REDACTED]"
    assert "super_secret_123" not in out.read_text()
