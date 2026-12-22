"""End-to-end Stage 9 integration test: positions -> runner -> depth -> tournament -> analysis -> plots."""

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
    # 1. Generate and freeze a tiny 3-position (1 early / 1 midgame / 1 late) dataset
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

    # 2. Fixed-depth benchmark across all 6 algorithms (depths 1 and 2, 1 random seed, 2 repeats)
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
    assert fd_meta["verification"]["actual_raw_rows"] == 3 * 2 * 6 * 2  # 72 rows
    assert fd_meta["verification"]["all_scores_match_minimax"] is True
    assert fd_meta["verification"]["all_moves_legal_and_optimal"] is True

    # 3. Cumulative depth-budget mini-run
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
    assert db_meta["verification"]["actual_raw_rows"] == 3 * 6 * 2  # 36 rows

    # 4. Tiny swapped-role tournament (1 opening x 2 roles x 2 opponents = 4 games at depth 2)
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

    # 5. Offline statistical analysis reading ONLY the raw CSVs produced above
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
    assert len(saved_report["ga_paired_comparisons"]) == 10  # 2 depths * 5 baselines
    assert all(r["value_agreement_pct"] == 100.0 for r in saved_report["correctness_audit"])

    # 6. Plot generation from the analysis CSVs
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
