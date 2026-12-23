"""Adım 12 Matplotlib grafik üretimi için birim testleri."""

from __future__ import annotations

from pathlib import Path

from src.experiments.plots import generate_all_plots


def test_generate_all_plots_creates_all_five_nonempty_pngs(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    analysis_dir = repo_root / "results" / "analysis" / "stage9_analysis_v1"

    # Birim testinin gerçek results/ dizinine dokunmaması için analiz CSV'lerini tmp_path'e kopyala
    for csv_file in analysis_dir.glob("*.csv"):
        (tmp_path / csv_file.name).write_bytes(csv_file.read_bytes())

    generated = generate_all_plots(analysis_dir=tmp_path, dpi=100)
    expected_keys = {
        "fig1_nodes_and_time_by_depth",
        "fig2_ga_vs_handcrafted_by_phase",
        "fig3_achievable_depth_10ms",
        "fig4_tournament_results_d4",
        "fig5_ga_training_convergence",
    }
    assert set(generated.keys()) == expected_keys
    for key, p_str in generated.items():
        p = Path(p_str)
        assert p.exists(), f"Missing plot {key}: {p}"
        assert p.stat().st_size > 5000, f"Plot {key} unexpectedly small: {p.stat().st_size} bytes"
