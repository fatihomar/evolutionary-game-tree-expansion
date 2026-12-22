"""Hand-verified small synthetic unit tests for Step 11 statistical analysis.

All toy data is built in-memory or in pytest's tmp_path and NEVER mixed with
actual Stage 9 experimental results.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.experiments.analysis import (
    analyze_tournament_paired_bootstrap,
    audit_correctness_table,
    compute_ga_paired_comparisons,
    safe_node_reduction_pct,
    safe_speedup,
    safe_value_agreement_pct,
    stratified_paired_bootstrap_metrics,
    summarize_fixed_depth_tables,
    validate_and_collapse_fixed_depth_raw,
)


def test_hand_calculated_formulas_and_zero_denominator_guards() -> None:
    # Hand example: GA expanded sum = 80, Ref expanded sum = 100 -> 20.0% reduction
    red, st_r = safe_node_reduction_pct(80.0, 100.0)
    assert red == pytest.approx(20.0)
    assert st_r == "defined"

    # GA slower: Ref time sum = 10 ms, GA time sum = 12.5 ms -> speedup = 0.8 (< 1 means GA slower)
    spd, st_s = safe_speedup(10.0, 12.5)
    assert spd == pytest.approx(0.8)
    assert st_s == "defined"

    # Value agreement: 18 matches out of 20 expected -> 90.0%
    agr, st_a = safe_value_agreement_pct(18, 20)
    assert agr == pytest.approx(90.0)
    assert st_a == "defined"

    # Division-by-zero guards return NaN + explicit 'undefined' label
    bad_red, bad_st_r = safe_node_reduction_pct(10.0, 0.0)
    bad_spd, bad_st_s = safe_speedup(10.0, 0.0)
    bad_agr, bad_st_a = safe_value_agreement_pct(0, 0)
    assert math.isnan(bad_red) and "undefined" in bad_st_r
    assert math.isnan(bad_spd) and "undefined" in bad_st_s
    assert math.isnan(bad_agr) and "undefined" in bad_st_a


def test_repeat_median_collapse_does_not_inflate_n_and_computes_exact_paired_metrics() -> None:
    # Hand-crafted 3-position toy dataset (1 early, 1 midgame, 1 late) with 3 timing repeats each:
    # Pos 0 (early):   HC exp=10, t=[4, 6, 5] (med=5)  | GA exp=8,  t=[3, 9, 4] (med=4) -> GA improved
    # Pos 1 (midgame): HC exp=20, t=[8, 10, 9] (med=9) | GA exp=20, t=[10, 8, 12] (med=10) -> tied
    # Pos 2 (late):    HC exp=10, t=[6, 6, 6] (med=6)  | GA exp=12, t=[6, 6, 6] (med=6) -> GA regressed
    #
    # Hand totals across 3 positions:
    #   HC exp sum = 40, GA exp sum = 40 -> node_reduction = 0.0%
    #   HC time sum = 5 + 9 + 6 = 20 ms, GA time sum = 4 + 10 + 6 = 20 ms -> speedup = 1.0
    #   improved=1, tied=1, regressed=1
    #   n_positions MUST be 3 (NOT 9 from 3 repeats!)
    rows = []
    specs = [
        ("p0", "early", "handcrafted", 10, [4.0, 6.0, 5.0]),
        ("p0", "early", "ga_frozen", 8, [3.0, 9.0, 4.0]),
        ("p1", "midgame", "handcrafted", 20, [8.0, 10.0, 9.0]),
        ("p1", "midgame", "ga_frozen", 20, [10.0, 8.0, 12.0]),
        ("p2", "late", "handcrafted", 10, [6.0, 6.0, 6.0]),
        ("p2", "late", "ga_frozen", 12, [6.0, 6.0, 6.0]),
    ]
    for pid, phase, algo, exp, times in specs:
        for rep, t_ms in enumerate(times, start=1):
            rows.append(
                {
                    "run_id": "toy",
                    "position_id": pid,
                    "phase": phase,
                    "algorithm": algo,
                    "depth": 3,
                    "seed": 101 if algo == "ga_frozen" else None,
                    "ordering_seed": None,
                    "training_seed": 101 if algo == "ga_frozen" else None,
                    "repeat": rep,
                    "best_move": 3,
                    "best_score": 5,
                    "visited_nodes": exp + 10,
                    "evaluated_nodes": 10,
                    "expanded_nodes": exp,
                    "cutoffs": 2,
                    "elapsed_ms": t_ms,
                }
            )

    raw_df = pd.DataFrame(rows)
    _, per_algo_pos = validate_and_collapse_fixed_depth_raw(raw_df)

    summ_overall, _ = summarize_fixed_depth_tables(per_algo_pos, n_bootstrap=200, bootstrap_seed=123)
    ga_row = summ_overall[summ_overall["algorithm"] == "ga_frozen"].iloc[0]
    assert ga_row["n_positions"] == 3  # repeats NOT counted as independent samples!
    assert ga_row["expanded_mean"] == pytest.approx(40.0 / 3.0, abs=1e-4)
    # Sample std (ddof=1) of [8, 20, 12]: mean=13.3333, var=((5.333^2 + 6.667^2 + 1.333^2)/2)=37.3333 -> sd=6.1101
    assert ga_row["expanded_std"] == pytest.approx(math.sqrt(37.3333333333), abs=1e-4)
    assert ga_row["elapsed_ms_mean"] == pytest.approx(20.0 / 3.0, abs=1e-4)

    comp_df, _ = compute_ga_paired_comparisons(
        per_algo_pos, baselines=("handcrafted",), n_bootstrap=200, bootstrap_seed=123
    )
    c = comp_df.iloc[0]
    assert c["n_paired_positions"] == 3
    assert c["node_reduction_pct"] == pytest.approx(0.0)
    assert c["speedup"] == pytest.approx(1.0)
    assert c["improved_positions"] == 1
    assert c["tied_positions"] == 1
    assert c["regressed_positions"] == 1


def test_correctness_audit_reports_missing_and_failed_separately() -> None:
    corr_df = pd.DataFrame(
        [
            {"depth": 3, "algorithm": "ga_frozen", "score_matches_minimax": True, "move_matches_minimax": True, "move_is_legal": True, "move_is_optimal": True},
            {"depth": 3, "algorithm": "ga_frozen", "score_matches_minimax": True, "move_matches_minimax": False, "move_is_legal": True, "move_is_optimal": True},
            {"depth": 3, "algorithm": "ga_frozen", "score_matches_minimax": False, "move_matches_minimax": False, "move_is_legal": True, "move_is_optimal": False},
        ]
    )
    audit = audit_correctness_table(corr_df, expected_per_depth_algo={(3, "ga_frozen"): 5})
    row = audit.iloc[0]
    assert row["expected_comparisons"] == 5
    assert row["observed_comparisons"] == 3
    assert row["missing_comparisons"] == 2
    assert row["score_matches"] == 2
    assert row["score_failed"] == 1
    assert row["value_agreement_pct"] == pytest.approx(40.0)  # 2 / 5 * 100


def test_stratified_paired_bootstrap_is_reproducible_and_tournament_clusters_pairs() -> None:
    ga_e = np.array([8.0, 9.0, 18.0, 19.0, 6.0, 7.0])
    ref_e = np.array([10.0, 10.0, 20.0, 20.0, 10.0, 10.0])
    ga_t = np.array([2.0, 2.5, 4.0, 4.5, 1.5, 2.0])
    ref_t = np.array([4.0, 4.0, 8.0, 8.0, 3.0, 3.0])
    phases = np.array(["early", "early", "midgame", "midgame", "late", "late"])

    ci1 = stratified_paired_bootstrap_metrics(ga_e, ref_e, ga_t, ref_t, phases, n_bootstrap=500, seed=42026)
    ci2 = stratified_paired_bootstrap_metrics(ga_e, ref_e, ga_t, ref_t, phases, n_bootstrap=500, seed=42026)
    assert ci1 == ci2
    assert ci1["node_reduction_pct"][0] > 0.0
    assert ci1["speedup"][0] > 1.0

    # Tournament hand example: 2 openings x 2 swapped roles = 4 games:
    # open_000: P1=win (1.0), P2=draw (0.5) -> pair score = 0.75
    # open_001: P1=win (1.0), P2=loss (0.0) -> pair score = 0.50
    # Overall: W=2, D=1, L=1 -> Win rate = 50.0%, Score rate = 2.5/4 = 62.5%
    t_df = pd.DataFrame(
        [
            {"opponent": "handcrafted", "depth": 4, "opening_id": "open_000", "ga_player": 1, "ga_outcome": "win", "ga_points": 1.0, "ga_total_expanded": 50, "ga_moves": 10, "opponent_total_expanded": 60, "opponent_moves": 10},
            {"opponent": "handcrafted", "depth": 4, "opening_id": "open_000", "ga_player": 2, "ga_outcome": "draw", "ga_points": 0.5, "ga_total_expanded": 50, "ga_moves": 10, "opponent_total_expanded": 60, "opponent_moves": 10},
            {"opponent": "handcrafted", "depth": 4, "opening_id": "open_001", "ga_player": 1, "ga_outcome": "win", "ga_points": 1.0, "ga_total_expanded": 50, "ga_moves": 10, "opponent_total_expanded": 60, "opponent_moves": 10},
            {"opponent": "handcrafted", "depth": 4, "opening_id": "open_001", "ga_player": 2, "ga_outcome": "loss", "ga_points": 0.0, "ga_total_expanded": 50, "ga_moves": 10, "opponent_total_expanded": 60, "opponent_moves": 10},
        ]
    )
    t_out = analyze_tournament_paired_bootstrap(t_df, n_bootstrap=500, bootstrap_seed=42026)
    tr = t_out.iloc[0]
    assert tr["n_games"] == 4
    assert tr["n_opening_pairs"] == 2
    assert tr["win_rate_pct"] == pytest.approx(50.0)
    assert tr["score_rate_pct"] == pytest.approx(62.5)
    assert 50.0 <= tr["score_rate_ci95_low_pct"] <= tr["score_rate_ci95_high_pct"] <= 75.0
