"""Adım 4 tek-konfigürasyon çalıştırıcısı için odaklanmış birim testleri."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.experiments.positions import load_position_set
from src.experiments.runner import (
    ALGORITHMS,
    FROZEN_GA_TRAINING_SEED,
    ROW_FIELDNAMES,
    load_frozen_ga_weights,
    run_single_configuration,
    run_single_position_spec,
)
from src.search import SearchResult, SearchStats


def _load_first_dev_position():
    repo_root = Path(__file__).resolve().parents[2]
    dev_set = load_position_set(repo_root / "results" / "datasets" / "dev_positions_6.json")
    return dev_set.positions[0]


def test_single_dev_position_all_six_algorithms_and_metric_invariants() -> None:
    pos = _load_first_dev_position()
    base_game = pos.to_game()
    board_before = base_game.get_board_copy()
    player_before = base_game.get_current_player()
    moves_before = base_game.get_move_count()
    ga_weights = load_frozen_ga_weights()

    scores: dict[str, int] = {}
    for algo in ALGORITHMS:
        kwargs = {"ordering_seed": 7001} if algo == "random_ordering" else {}
        if algo == "ga_frozen":
            kwargs["ga_weights"] = ga_weights

        outcome = run_single_configuration(
            base_game,
            algorithm=algo,
            depth=3,
            run_id="step4_unit_check",
            position_id=pos.position_id,
            phase=pos.phase,
            repeat=1,
            **kwargs,
        )

        # Orijinal oyun durumu değişmeden kalmalıdır (game.clone() üzerinde arama yapıldı)
        assert base_game.get_board_copy() == board_before
        assert base_game.get_current_player() == player_before
        assert base_game.get_move_count() == moves_before

        # SearchResult ve SearchStats nesnelerini doğrudan yeniden kullan
        assert isinstance(outcome.search_result, SearchResult)
        assert isinstance(outcome.search_result.stats, SearchStats)

        row = outcome.row
        assert tuple(row.to_dict().keys()) == ROW_FIELDNAMES
        assert row.run_id == "step4_unit_check"
        assert row.position_id == pos.position_id
        assert row.phase == pos.phase
        assert row.algorithm == algo
        assert row.depth == 3
        assert row.repeat == 1
        assert row.best_move in base_game.get_legal_moves()

        # Metrik ilişkileri ve tek seferlik saniye -> ms dönüşümü
        stats = outcome.search_result.stats
        assert row.visited_nodes == stats.visited_nodes
        assert row.evaluated_nodes == stats.evaluated_nodes
        assert row.expanded_nodes == stats.visited_nodes - stats.evaluated_nodes
        assert row.expanded_nodes >= 0
        assert row.cutoffs == stats.cutoffs
        assert row.elapsed_ms == pytest.approx(stats.elapsed_time * 1000.0)
        assert row.elapsed_ms >= 0.0

        # Katı seed semantiği: deterministik GA-dışı yöntemler için yapay seed atanmaz
        if algo == "random_ordering":
            assert row.ordering_seed == 7001
            assert row.training_seed is None
            assert row.seed == 7001
        elif algo == "ga_frozen":
            assert row.ordering_seed is None
            assert row.training_seed == FROZEN_GA_TRAINING_SEED == 101
            assert row.seed == 101
        else:
            assert row.ordering_seed is None
            assert row.training_seed is None
            assert row.seed is None

        scores[algo] = row.best_score

    # Her konfigürasyon referans Minimax best_score değeriyle eşleşir
    ref_score = scores["minimax"]
    for algo, sc in scores.items():
        assert sc == ref_score, f"{algo} best_score {sc} != minimax {ref_score}"


def test_seed_validation_rejects_synthetic_or_missing_seeds() -> None:
    pos = _load_first_dev_position()

    with pytest.raises(ValueError, match="requires ordering_seed"):
        run_single_position_spec(pos, algorithm="random_ordering", depth=2, run_id="check")

    with pytest.raises(ValueError, match="must not receive a training_seed"):
        run_single_position_spec(
            pos, algorithm="random_ordering", depth=2, run_id="check", ordering_seed=7001, training_seed=101
        )

    for det_algo in ("minimax", "alphabeta_default", "center_first", "handcrafted"):
        with pytest.raises(ValueError, match="synthetic ordering_seed"):
            run_single_position_spec(pos, algorithm=det_algo, depth=2, run_id="check", ordering_seed=7001)
        with pytest.raises(ValueError, match="training_seed"):
            run_single_position_spec(pos, algorithm=det_algo, depth=2, run_id="check", training_seed=101)

    with pytest.raises(ValueError, match="must not receive ordering_seed"):
        run_single_position_spec(pos, algorithm="ga_frozen", depth=2, run_id="check", ordering_seed=7001)


def test_random_ordering_is_reproducible_for_same_ordering_seed() -> None:
    pos = _load_first_dev_position()
    r1 = run_single_position_spec(pos, algorithm="random_ordering", depth=3, run_id="r1", ordering_seed=7001)
    r2 = run_single_position_spec(pos, algorithm="random_ordering", depth=3, run_id="r2", ordering_seed=7001)

    assert r1.row.best_move == r2.row.best_move
    assert r1.row.best_score == r2.row.best_score
    assert r1.row.visited_nodes == r2.row.visited_nodes
    assert r1.row.evaluated_nodes == r2.row.evaluated_nodes
    assert r1.row.expanded_nodes == r2.row.expanded_nodes
    assert r1.row.cutoffs == r2.row.cutoffs
