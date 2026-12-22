"""Comprehensive Step 5 correctness and Search Equivalence tests for all 6 methods.

Verifies correctness, game-state immutability, move-orderer permutation contract,
seed determinism, fixed-root move optimality on ties, edge cases, and fail-fast
diagnostics. Intentionally makes NO assertions about speedup or node reduction.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.experiments.positions import load_position_set
from src.experiments.runner import (
    ALGORITHMS,
    EquivalenceViolationError,
    SingleRunOutcome,
    build_move_orderer,
    evaluate_move_from_fixed_root,
    load_frozen_ga_weights,
    run_single_configuration,
    verify_outcome_against_minimax,
)
from src.ga.fitness import _verify_chosen_move_score
from src.game import COLS, PLAYER_1, PLAYER_2, ROWS, ConnectFourGame
from src.search import center_first_orderer, minimax_search

DRAW_GRID_BOTTOM_UP: tuple[tuple[int, ...], ...] = (
    (1, 1, 2, 2, 1, 1, 2),
    (2, 2, 1, 1, 2, 2, 1),
    (1, 1, 2, 2, 1, 1, 2),
    (2, 2, 1, 1, 2, 2, 1),
    (1, 1, 2, 2, 1, 1, 2),
    (2, 2, 1, 1, 2, 2, 1),
)


def _game_from_moves(moves: tuple[int, ...], starting_player: int = PLAYER_1) -> ConnectFourGame:
    game = ConnectFourGame(starting_player=starting_player)
    for col in moves:
        game.make_move(col)
    return game


def _build_near_draw_game(move_limit: int) -> ConnectFourGame:
    game = ConnectFourGame(starting_player=PLAYER_1)
    heights = [0] * COLS
    for _ in range(move_limit):
        player = game.get_current_player()
        chosen = next(
            col
            for col in sorted(range(COLS), key=lambda c: heights[c])
            if heights[col] < ROWS and DRAW_GRID_BOTTOM_UP[heights[col]][col] == player
        )
        game.make_move(chosen)
        heights[chosen] += 1
    return game


def _snapshot_game(game: ConnectFourGame) -> tuple[object, ...]:
    return (
        game.get_board_copy(),
        game.get_current_player(),
        game.get_status(),
        game.get_winner(),
        game.get_move_count(),
        game.get_last_move(),
    )


def _tactical_and_edge_cases() -> list[tuple[str, str, ConnectFourGame, tuple[int, ...]]]:
    """Build deterministic tactical and edge-case Connect Four states."""
    # 1. Immediate win for P1 at col 3 (0,1,2 bottom row for P1)
    imm_win_p1 = _game_from_moves((0, 6, 1, 6, 2, 5))
    # 2. Immediate win for P2 at col 3
    imm_win_p2 = _game_from_moves((0, 6, 1, 6, 2, 5), starting_player=PLAYER_2)
    # 3. Immediate block required by P2 at col 3 (P1 threatens 0,1,2,3)
    imm_block_p2 = _game_from_moves((0, 6, 1, 6, 2))
    # 4. Full column (col 3 has 6 discs -> only 6 legal moves remain)
    full_col_3 = _game_from_moves((3, 3, 3, 3, 3, 3, 2, 4))
    # 5. Symmetric board where mirrored columns (e.g. 2 & 4, 1 & 5, 0 & 6) tie in optimal value
    symmetric_tie = _game_from_moves((3, 3))
    # 6. Endgame with only 2 empty cells left before draw
    near_draw_40 = _build_near_draw_game(40)
    # 7. Terminal win board (P1 won vertically in col 0)
    terminal_win = _game_from_moves((0, 1, 0, 1, 0, 1, 0))
    # 8. Terminal draw board (42 moves, no winner)
    terminal_draw = _build_near_draw_game(42)

    assert full_col_3.get_legal_moves() == [0, 1, 2, 4, 5, 6]
    assert not imm_win_p1.is_terminal()
    assert not imm_win_p2.is_terminal()
    assert not imm_block_p2.is_terminal()
    assert not full_col_3.is_terminal()
    assert not symmetric_tie.is_terminal()
    assert not near_draw_40.is_terminal()
    assert terminal_win.is_terminal() and terminal_win.get_winner() == PLAYER_1
    assert terminal_draw.is_terminal() and terminal_draw.is_draw()

    return [
        ("immediate_win_p1", "early", imm_win_p1, (1, 2, 3)),
        ("immediate_win_p2", "early", imm_win_p2, (1, 2, 3)),
        ("immediate_block_p2", "early", imm_block_p2, (2, 3)),
        ("full_column_3", "midgame", full_col_3, (1, 2, 3)),
        ("symmetric_tie_board", "early", symmetric_tie, (1, 2, 3)),
        ("near_draw_40_plies", "late", near_draw_40, (2, 3)),
        ("terminal_win_state", "early", terminal_win, (2,)),
        ("terminal_draw_state", "late", terminal_draw, (2,)),
    ]


@pytest.mark.parametrize("depth", [2, 3])
def test_dev_sample_all_six_algorithms_preserve_equivalence_and_state(depth: int) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dev_set = load_position_set(repo_root / "results" / "datasets" / "dev_positions_6.json")
    ga_weights = load_frozen_ga_weights()

    for pos in dev_set.positions:
        game = pos.to_game()
        snapshot_before = _snapshot_game(game)

        mm_outcome = run_single_configuration(
            game,
            algorithm="minimax",
            depth=depth,
            run_id="step5_dev_equiv",
            position_id=pos.position_id,
            phase=pos.phase,
        )
        assert _snapshot_game(game) == snapshot_before

        for algo in ALGORITHMS:
            seeds = (7001, 7002) if algo == "random_ordering" else (None,)
            for ord_seed in seeds:
                outcome = run_single_configuration(
                    game,
                    algorithm=algo,
                    depth=depth,
                    run_id="step5_dev_equiv",
                    position_id=pos.position_id,
                    phase=pos.phase,
                    ordering_seed=ord_seed,
                    ga_weights=ga_weights if algo == "ga_frozen" else None,
                )
                assert _snapshot_game(game) == snapshot_before
                ver = verify_outcome_against_minimax(game, outcome, mm_outcome, raise_on_failure=True)
                assert ver.score_matches_minimax is True
                assert ver.move_is_legal is True
                assert ver.move_is_optimal is True


def test_tactical_and_edge_cases_all_six_algorithms() -> None:
    ga_weights = load_frozen_ga_weights()

    for case_id, phase, game, depths in _tactical_and_edge_cases():
        snapshot_before = _snapshot_game(game)
        for depth in depths:
            mm_outcome = run_single_configuration(
                game,
                algorithm="minimax",
                depth=depth,
                run_id="step5_edge",
                position_id=case_id,
                phase=phase,
            )
            assert _snapshot_game(game) == snapshot_before

            for algo in ALGORITHMS:
                ord_seed = 7001 if algo == "random_ordering" else None
                outcome = run_single_configuration(
                    game,
                    algorithm=algo,
                    depth=depth,
                    run_id="step5_edge",
                    position_id=case_id,
                    phase=phase,
                    ordering_seed=ord_seed,
                    ga_weights=ga_weights if algo == "ga_frozen" else None,
                )
                assert _snapshot_game(game) == snapshot_before
                ver = verify_outcome_against_minimax(game, outcome, mm_outcome, raise_on_failure=True)
                assert ver.score_matches_minimax is True
                assert ver.move_is_legal is True
                assert ver.move_is_optimal is True

                if case_id == "immediate_win_p1":
                    assert outcome.row.best_move == 3
                elif case_id == "immediate_win_p2":
                    assert outcome.row.best_move == 3
                elif case_id == "immediate_block_p2":
                    assert outcome.row.best_move == 3
                elif case_id == "full_column_3":
                    assert outcome.row.best_move != 3
                elif game.is_terminal():
                    assert outcome.row.best_move is None
                    assert outcome.row.visited_nodes == 1
                    assert outcome.row.evaluated_nodes == 1
                    assert outcome.row.expanded_nodes == 0
                    assert outcome.row.cutoffs == 0


def test_every_move_orderer_returns_exact_permutation_without_mutating_inputs() -> None:
    ga_weights = load_frozen_ga_weights()
    cases = [
        _game_from_moves(()),
        _game_from_moves((3, 3, 3, 3, 3, 3, 2, 4)),  # full col 3
        _game_from_moves((0, 6, 1, 6, 2)),
    ]

    for idx, game in enumerate(cases):
        legal = game.get_legal_moves()
        legal_snapshot = list(legal)
        game_snapshot = _snapshot_game(game)

        for algo in ("random_ordering", "center_first", "handcrafted", "ga_frozen"):
            orderer = build_move_orderer(
                algo,
                position_id=f"perm_{idx}",
                depth=3,
                ordering_seed=7001 if algo == "random_ordering" else None,
                ga_weights=ga_weights if algo == "ga_frozen" else None,
            )
            assert orderer is not None
            ordered = orderer(game, legal)
            assert legal == legal_snapshot  # input list untouched
            assert _snapshot_game(game) == game_snapshot  # game untouched
            assert isinstance(ordered, list)
            assert len(ordered) == len(legal)
            assert len(set(ordered)) == len(legal)
            assert set(ordered) == set(legal)


def test_same_seed_reproduces_all_deterministic_fields_except_time() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dev_set = load_position_set(repo_root / "results" / "datasets" / "dev_positions_6.json")
    pos = dev_set.positions[1]
    game = pos.to_game()
    ga_weights = load_frozen_ga_weights()

    for algo in ALGORITHMS:
        ord_seed = 7005 if algo == "random_ordering" else None
        r1 = run_single_configuration(
            game,
            algorithm=algo,
            depth=3,
            run_id="det_1",
            position_id=pos.position_id,
            phase=pos.phase,
            ordering_seed=ord_seed,
            ga_weights=ga_weights if algo == "ga_frozen" else None,
        )
        r2 = run_single_configuration(
            game,
            algorithm=algo,
            depth=3,
            run_id="det_2",
            position_id=pos.position_id,
            phase=pos.phase,
            ordering_seed=ord_seed,
            ga_weights=ga_weights if algo == "ga_frozen" else None,
        )
        assert r1.row.best_move == r2.row.best_move
        assert r1.row.best_score == r2.row.best_score
        assert r1.row.visited_nodes == r2.row.visited_nodes
        assert r1.row.evaluated_nodes == r2.row.evaluated_nodes
        assert r1.row.expanded_nodes == r2.row.expanded_nodes
        assert r1.row.cutoffs == r2.row.cutoffs


def test_tie_between_optimal_moves_records_move_mismatch_separately_and_verifies_optimality() -> None:
    # Fill column 3 completely so mirrored pairs (0,6), (1,5), (2,4) are symmetric.
    # Minimax inspects 0..6 and picks the leftmost tied optimal move; a random ordering
    # that visits a mirrored tied optimal column first picks that alternative optimal move!
    sym_full_center = _game_from_moves((3, 3, 3, 3, 3, 3))
    depth = 1
    mm_outcome = run_single_configuration(
        sym_full_center,
        algorithm="minimax",
        depth=depth,
        run_id="tie_test",
        position_id="sym_full_center",
        phase="early",
    )
    optimal_moves = {
        col
        for col in sym_full_center.get_legal_moves()
        if evaluate_move_from_fixed_root(sym_full_center, chosen_move=col, depth=depth)
        == mm_outcome.row.best_score
    }
    assert len(optimal_moves) >= 2
    assert mm_outcome.row.best_move == min(optimal_moves)

    found_different_optimal_move = False
    for seed in range(7001, 7030):
        rand_outcome = run_single_configuration(
            sym_full_center,
            algorithm="random_ordering",
            depth=depth,
            run_id="tie_test",
            position_id="sym_full_center",
            phase="early",
            ordering_seed=seed,
        )
        ver = verify_outcome_against_minimax(sym_full_center, rand_outcome, mm_outcome, raise_on_failure=True)
        assert ver.score_matches_minimax is True
        assert ver.move_is_legal is True
        assert ver.move_is_optimal is True
        if not ver.move_matches_minimax:
            found_different_optimal_move = True
            assert rand_outcome.row.best_move in optimal_moves
            assert rand_outcome.row.best_move != mm_outcome.row.best_move
            assert ver.verified_move_score == mm_outcome.row.best_score
            break

    assert found_different_optimal_move is True


def test_fixed_root_verifier_matches_ga_fitness_and_avoids_naive_negation_trap() -> None:
    # Position where P1 has an open 3-in-a-row threat after playing col 2 (or similar asymmetric eval).
    # Demonstrate directly that naive -minimax_search(child, d-1).best_score can disagree with fixed-root score
    # due to asymmetric evaluator weights (THREE_WEIGHT=10 vs OPP_THREE_WEIGHT=12), while our
    # evaluate_move_from_fixed_root matches both minimax_search(parent, d) and src.ga.fitness._verify_chosen_move_score.
    game = _game_from_moves((3, 0, 2, 0, 4, 6))  # P1 to move; plays col 1 or 5 to create open three
    depth = 2
    mm_parent = minimax_search(game.clone(), depth=depth)
    assert mm_parent.best_move is not None

    fixed_score = evaluate_move_from_fixed_root(game, chosen_move=mm_parent.best_move, depth=depth)
    roula_score, _, _, _ = _verify_chosen_move_score(
        game,
        chosen_move=mm_parent.best_move,
        depth=depth,
        root_player=game.get_current_player(),
        orderer=center_first_orderer,
    )
    assert fixed_score == mm_parent.best_score == roula_score

    # Check across several positions/moves that fixed_score ALWAYS equals roula_score
    for col in game.get_legal_moves():
        s_ours = evaluate_move_from_fixed_root(game, chosen_move=col, depth=depth)
        s_roula, _, _, _ = _verify_chosen_move_score(
            game,
            chosen_move=col,
            depth=depth,
            root_player=game.get_current_player(),
            orderer=center_first_orderer,
        )
        assert s_ours == s_roula

    # Explicitly confirm the naive child-negation trap exists on asymmetric threats:
    found_asymmetry = False
    for col in game.get_legal_moves():
        child = game.clone()
        child.make_move(col)
        if child.is_terminal():
            continue
        naive_negated = -minimax_search(child, depth=depth - 1).best_score
        fixed_val = evaluate_move_from_fixed_root(game, chosen_move=col, depth=depth)
        if naive_negated != fixed_val:
            found_asymmetry = True
            break
    assert found_asymmetry is True


def test_verification_stops_with_diagnostics_on_score_mismatch_or_suboptimal_move() -> None:
    game = _game_from_moves((0, 6, 1, 6, 2, 5))  # Immediate win for P1 at col 3!
    depth = 2
    mm_outcome = run_single_configuration(
        game,
        algorithm="minimax",
        depth=depth,
        run_id="diag_test",
        position_id="imm_win_diag",
        phase="early",
    )
    rand_outcome = run_single_configuration(
        game,
        algorithm="random_ordering",
        depth=depth,
        run_id="diag_test",
        position_id="imm_win_diag",
        phase="early",
        ordering_seed=7009,
    )

    # 1. Corrupt best_score -> must raise with position_id, depth, and seed
    bad_score_outcome = SingleRunOutcome(
        row=replace(rand_outcome.row, best_score=rand_outcome.row.best_score - 1),
        search_result=rand_outcome.search_result,
    )
    with pytest.raises(EquivalenceViolationError) as exc_score:
        verify_outcome_against_minimax(game, bad_score_outcome, mm_outcome, raise_on_failure=True)
    msg_score = str(exc_score.value)
    assert "imm_win_diag" in msg_score
    assert "depth=2" in msg_score
    assert "ordering_seed=7009" in msg_score

    # 2. Keep correct best_score, but replace best_move with a legal NON-optimal move (col 0 instead of winning col 3)
    suboptimal_move_outcome = SingleRunOutcome(
        row=replace(rand_outcome.row, best_move=0),
        search_result=rand_outcome.search_result,
    )
    with pytest.raises(EquivalenceViolationError) as exc_move:
        verify_outcome_against_minimax(game, suboptimal_move_outcome, mm_outcome, raise_on_failure=True)
    msg_move = str(exc_move.value)
    assert "imm_win_diag" in msg_move
    assert "depth=2" in msg_move
    assert "ordering_seed=7009" in msg_move
    assert "actual_move=0" in msg_move

    # 3. Illegal move -> must also stop with diagnostics
    illegal_move_outcome = SingleRunOutcome(
        row=replace(rand_outcome.row, best_move=99),
        search_result=rand_outcome.search_result,
    )
    with pytest.raises(EquivalenceViolationError, match="legal=False"):
        verify_outcome_against_minimax(game, illegal_move_outcome, mm_outcome, raise_on_failure=True)
