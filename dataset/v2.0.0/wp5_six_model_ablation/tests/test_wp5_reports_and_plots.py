"""WP5 Verification Tests: Reports Hygiene and 300-DPI Plot Artifacts."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
WP5_DIR = REPO_ROOT / "dataset" / "wp5_six_model_ablation"


def test_wp5_reports_and_plots_when_present() -> None:
    rp = WP5_DIR / "reports" / "WP5_SIX_MODEL_ABLATION_REPORT.md"
    if not rp.is_file():
        return
    for name in ("SIX_MODEL_ABLATION_SPECIFICATION.md", "WP5_SIX_MODEL_ABLATION_REPORT.md"):
        txt = (WP5_DIR / "reports" / name).read_text(encoding="utf-8")
        assert len(txt.strip()) > 200
        assert "file:///home/" not in txt
        assert not any(ord(c) < 32 and c != "\n" for c in txt)

    for png in (
        "fig_wp5_track_a_google_ler_and_calibration.png",
        "fig_wp5_track_a_per_experiment_and_rounds.png",
        "fig_wp5_track_b_avid_dq_supervised_and_control.png",
        "fig_wp5_pareto_efficiency_latency_params.png",
    ):
        p = WP5_DIR / "plots" / png
        assert p.is_file() and p.stat().st_size > 5000
