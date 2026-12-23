"""Uçtan uca Aşama 9 entegrasyon testi: pozisyonlar -> çalıştırıcı -> derinlik -> turnuva -> analiz -> grafikler."""

from __future__ import annotations

import json
from pathlib import Path

from src.experiments.analysis import run_full_analysis
from src.experiments.depth_budget import run_achievable_depth_experiment
from src.experiments.plots import generate_all_plots
from src.experiments.positions import (
    generate_independent_position_set,
    save_position_set,
    validate_position_set,
)
from src.experiments.runner import run_fixed_depth_experiment
from src.experiments.tournament import run_tournament_experiment


def test_end_to_end_stage9_pipeline_from_positions_to_analysis_and_plots(tmp_path: Path) -> None:
    # 1. Küçük 3 pozisyonlu (1 early / 1 midgame / 1 late) bir veri seti üret ve dondur
    pos_set = generate_independent_position_set(
        name="integration_tiny_3",
        id_prefix="int_pos",
        size=3,
        dataset_seed=39901,
        excluded_keys=frozenset(),
    )
    validate_position_set(
        pos_set,
        expected_count=3,
        expected_phase_counts={"early": 1, "midgame": 1, "late": 1},
    )
    ds_path = tmp_path / "datasets" / "tiny_3.json"
    save_position_set(pos_set, ds_path)

    # 2. Tüm 6 algoritma için sabit derinlik kıyaslaması (derinlik 1 ve 2, 1 rastgele seed, 2 tekrar)
    fd_meta = run_fixed_depth_experiment(
        dataset_path=ds_path,
        output_dir=tmp_path / "runs",
        depths=(1, 2),
        random_seeds=(7001,),
        repeats=2,
        run_id="int_fixed",
        mode="smoke",
        measure_overhead=True,
        overhead_repeats=1,
    )
    assert fd_meta["status"] == "COMPLETED"
    assert fd_meta["verification"]["actual_raw_rows"] == 3 * 2 * 6 * 2  # 72 satır
    assert fd_meta["verification"]["all_scores_match_minimax"] is True
    assert fd_meta["verification"]["all_moves_legal_and_optimal"] is True

    # 3. Kümülatif derinlik bütçesi mini çalıştırması
    db_meta = run_achievable_depth_experiment(
        dataset_path=ds_path,
        output_dir=tmp_path / "runs",
        budget_ms=5.0,
        depth_cap=3,
        random_seeds=(7001,),
        repeats=2,
        run_id="int_depth",
        mode="smoke",
    )
    assert db_meta["status"] == "COMPLETED"
    assert db_meta["verification"]["actual_raw_rows"] == 3 * 6 * 2  # 36 satır

    # 4. Küçük değişimli-rol turnuvası (1 açılış x 2 rol x 2 rakip = derinlik 2'de 4 oyun)
    t_meta = run_tournament_experiment(
        output_dir=tmp_path / "runs",
        opponents=("handcrafted", "center_first"),
        num_openings=1,
        depth=2,
        openings_seed=9101,
        run_id="int_tourney",
        mode="smoke",
        verbose=False,
    )
    assert t_meta["status"] == "COMPLETED"
    assert t_meta["verification"]["actual_games"] == 4

    # 5. YALNIZCA yukarıda üretilen ham CSV dosyalarını okuyan çevrimdışı istatistiksel analiz
    analysis_report = run_full_analysis(
        fixed_depth_dir=tmp_path / "runs" / "int_fixed",
        output_dir=tmp_path / "analysis",
        analysis_id="int_analysis",
        depth_budget_dir=tmp_path / "runs" / "int_depth",
        tournament_dir=tmp_path / "runs" / "int_tourney",
        n_bootstrap=200,
        bootstrap_seed=42026,
    )
    assert analysis_report["status"] == "COMPLETED"
    saved_report = json.loads(
        (tmp_path / "analysis" / "int_analysis" / "analysis_report.json").read_text(encoding="utf-8")
    )
    assert len(saved_report["ga_paired_comparisons"]) == 10  # 2 derinlik * 5 taban yöntem (baseline)
    assert all(r["value_agreement_pct"] == 100.0 for r in saved_report["correctness_audit"])

    # 6. Analiz CSV dosyalarından grafik üretimi
    generated_plots = generate_all_plots(analysis_dir=tmp_path / "analysis" / "int_analysis", dpi=80)
    assert set(generated_plots.keys()) == {
        "fig1_nodes_and_time_by_depth",
        "fig2_ga_vs_handcrafted_by_phase",
        "fig3_achievable_depth_10ms",
        "fig4_tournament_results_d4",
    }
    for p_str in generated_plots.values():
        p = Path(p_str)
        assert p.exists() and p.stat().st_size > 4000
