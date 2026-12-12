"""Minimax, değerlendirme fonksiyonu ve arama istatistikleri birim testleri."""

import ast
from dataclasses import fields
from pathlib import Path

import pytest

from src.game import COLS, CONNECT_N, EMPTY, PLAYER_1, PLAYER_2, ROWS, ConnectFourGame
from src.search import (
    WIN_SCORE,
    SearchResult,
    SearchStats,
    evaluate_board,
    evaluate_terminal,
    minimax_search,
)
from src.search.evaluator import WINDOWS

DRAW_GRID_BOTTOM_UP: list[list[int]] = [
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
]


def _play_partial_grid(game: ConnectFourGame, target_grid: list[list[int]], move_limit: int) -> None:
    """Hedef tahta düzenini belirtilen hamle sayısına kadar kurallara uygun oynar."""
    heights = [0] * COLS
    for _ in range(move_limit):
        player = game.get_current_player()
        chosen = next(
            col
            for col in sorted(range(COLS), key=lambda c: heights[c])
            if heights[col] < ROWS and target_grid[heights[col]][col] == player
        )
        game.make_move(chosen)
        heights[chosen] += 1


def test_stats_and_result_separation_schema() -> None:
    stats_fields = [f.name for f in fields(SearchStats)]
    result_fields = [f.name for f in fields(SearchResult)]

    assert stats_fields == ["visited_nodes", "evaluated_nodes", "cutoffs", "depth", "elapsed_time"]
    assert result_fields == ["best_move", "best_score", "stats"]


def test_evaluator_has_69_valid_windows() -> None:
    assert len(WINDOWS) == 69
    for window in WINDOWS:
        assert len(window) == CONNECT_N
        for r, c in window:
            assert 0 <= r < ROWS
            assert 0 <= c < COLS


def test_evaluator_empty_center_and_symmetry() -> None:
    g1 = ConnectFourGame(starting_player=PLAYER_1)
    assert evaluate_board(g1, PLAYER_1) == 0
    assert evaluate_board(g1, PLAYER_2) == 0

    g1.make_move(3)
    score_p1 = evaluate_board(g1, PLAYER_1)
    score_p2 = evaluate_board(g1, PLAYER_2)
    assert score_p1 > 0
    assert score_p2 < 0
    assert abs(score_p1) < WIN_SCORE

    # PLAYER_1 ve PLAYER_2 bakış açısı simetrisi
    g2 = ConnectFourGame(starting_player=PLAYER_2)
    g2.make_move(3)
    assert evaluate_board(g2, PLAYER_2) == score_p1
    assert evaluate_board(g2, PLAYER_1) == score_p2


def test_evaluate_terminal_win_loss_draw_and_errors() -> None:
    game = ConnectFourGame()
    with pytest.raises(ValueError):
        evaluate_terminal(game, PLAYER_1, depth=3)

    # P1 kazanır
    for col in (0, 0, 1, 1, 2, 2, 3):
        game.make_move(col)

    assert evaluate_terminal(game, PLAYER_1, depth=3) == WIN_SCORE + 3
    assert evaluate_terminal(game, PLAYER_2, depth=3) == -(WIN_SCORE + 3)
    assert evaluate_terminal(game, PLAYER_1, depth=4) > evaluate_terminal(game, PLAYER_1, depth=2)
    assert evaluate_terminal(game, PLAYER_2, depth=1) > evaluate_terminal(game, PLAYER_2, depth=3)

    # Beraberlik
    draw_game = ConnectFourGame()
    _play_partial_grid(draw_game, DRAW_GRID_BOTTOM_UP, 42)
    assert evaluate_terminal(draw_game, PLAYER_1, depth=2) == 0
    assert evaluate_terminal(draw_game, PLAYER_2, depth=2) == 0

    with pytest.raises(ValueError):
        evaluate_terminal(draw_game, True, depth=1)  # type: ignore[arg-type]


def test_minimax_exact_node_counts_on_empty_board() -> None:
    game = ConnectFourGame()

    res_d1 = minimax_search(game, depth=1)
    assert res_d1.best_move == 3  # Merkez sütun en yüksek sezgisel puanı verir
    assert res_d1.stats.visited_nodes == 1 + 7
    assert res_d1.stats.evaluated_nodes == 7
    assert res_d1.stats.cutoffs == 0
    assert res_d1.stats.depth == 1
    assert res_d1.stats.elapsed_time >= 0.0

    res_d2 = minimax_search(game, depth=2)
    assert res_d2.stats.visited_nodes == 1 + 7 + 49
    assert res_d2.stats.evaluated_nodes == 49
    assert res_d2.stats.cutoffs == 0
    assert res_d2.stats.depth == 2


@pytest.mark.parametrize("starting_player", [PLAYER_1, PLAYER_2])
def test_minimax_finds_immediate_winning_move_both_players(starting_player: int) -> None:
    game = ConnectFourGame(starting_player=starting_player)
    # İlk oyuncu (5,0), (5,1), (5,2) yerleştirir; 3. sütun anında kazandırır
    for col in (0, 6, 1, 6, 2, 5):
        game.make_move(col)

    result = minimax_search(game, depth=2)
    assert result.best_move == 3
    assert result.best_score == WIN_SCORE + 1


def test_minimax_blocks_immediate_opponent_threat_with_depth_2() -> None:
    game = ConnectFourGame()
    # P1: 0, 1, 2 (sütun 3'te anlık kazanma tehdidi); sıra P2'de
    for col in (0, 6, 1, 6, 2):
        game.make_move(col)

    assert game.get_current_player() == PLAYER_2
    result = minimax_search(game, depth=2)
    assert result.best_move == 3
    assert result.best_score > -WIN_SCORE


def test_minimax_prefers_faster_win_over_slower_win() -> None:
    game = ConnectFourGame()
    # P1: sütun 3'te 1 hamlede kazanabilir; ayrıca sütun 5'te sonraki turlarda da kazanma ihtimali var
    for col in (0, 6, 1, 6, 2, 5):
        game.make_move(col)

    result = minimax_search(game, depth=3)
    assert result.best_move == 3
    assert result.best_score == WIN_SCORE + 2


def test_minimax_detects_forced_loss_and_handles_draw_move() -> None:
    # Zorunlu kayıp: P1'in (5,1), (5,2), (5,3) taşları var; hem sütun 0 hem sütun 4 açık (çift tehdit)
    loss_game = ConnectFourGame()
    for col in (1, 6, 2, 6, 3):
        loss_game.make_move(col)

    loss_result = minimax_search(loss_game, depth=2)
    assert loss_result.best_move is not None
    assert loss_result.best_score == -(WIN_SCORE + 0)

    # 41. hamleden sonra son tek hamle beraberliğe götürür
    draw_game = ConnectFourGame()
    _play_partial_grid(draw_game, DRAW_GRID_BOTTOM_UP, 41)
    last_open_col = draw_game.get_legal_moves()[0]

    draw_result = minimax_search(draw_game, depth=2)
    assert draw_result.best_move == last_open_col
    assert draw_result.best_score == 0


def test_minimax_on_already_terminal_game() -> None:
    game = ConnectFourGame()
    for col in (0, 0, 1, 1, 2, 2, 3):
        game.make_move(col)

    res = minimax_search(game, depth=3)
    assert res.best_move is None
    assert res.best_score == WIN_SCORE + 3
    assert res.stats.visited_nodes == 1
    assert res.stats.evaluated_nodes == 1
    assert res.stats.cutoffs == 0


def test_minimax_preserves_game_engine_state_and_restores_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = ConnectFourGame()
    for col in (3, 3, 2, 4, 2, 5):
        game.make_move(col)

    before_board = game.get_board_copy()
    before_player = game.get_current_player()
    before_status = game.get_status()
    before_winner = game.get_winner()
    before_count = game.get_move_count()
    before_last = game.get_last_move()
    before_moves = game.get_legal_moves()

    r1 = minimax_search(game, depth=3)
    r2 = minimax_search(game, depth=3)

    # Durum bütünlüğü ve determinizm
    assert game.get_board_copy() == before_board
    assert game.get_current_player() == before_player
    assert game.get_status() is before_status
    assert game.get_winner() == before_winner
    assert game.get_move_count() == before_count
    assert game.get_last_move() == before_last
    assert game.get_legal_moves() == before_moves
    assert r1.best_move == r2.best_move
    assert r1.best_score == r2.best_score
    assert r1.stats.visited_nodes == r2.stats.visited_nodes

    # Hata durumunda dahi try/finally ile tahta durumunun geri yüklendiğinin doğrulanması
    def boom(_game: ConnectFourGame, _player: int) -> int:
        raise RuntimeError("Simüle edilmiş hata")

    monkeypatch.setattr("src.search.minimax.evaluate_board", boom)
    with pytest.raises(RuntimeError, match="Simüle edilmiş hata"):
        minimax_search(game, depth=2)

    assert game.get_board_copy() == before_board
    assert game.get_current_player() == before_player
    assert game.get_move_count() == before_count
    assert game.get_last_move() == before_last


@pytest.mark.parametrize("bad_depth", [0, -1, -5, True, False, None, 1.5, "2"])
def test_minimax_rejects_invalid_depth(bad_depth: object) -> None:
    game = ConnectFourGame()
    with pytest.raises(ValueError):
        minimax_search(game, depth=bad_depth)  # type: ignore[arg-type]


def test_search_module_uses_only_public_game_api_and_stdlib() -> None:
    forbidden = {"numpy", "pandas", "matplotlib", "pytest", "ga", "experiments", "ui"}
    search_dir = Path("src/search")

    for py_file in search_dir.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "_board"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                assert parts.isdisjoint(forbidden)
                assert node.module != "src.game.board"
