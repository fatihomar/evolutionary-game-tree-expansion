"""Alpha-Beta Pruning birim ve sınır durum testleri."""

import ast
from pathlib import Path

import pytest

import src.search as search_pkg
from src.game import COLS, PLAYER_1, PLAYER_2, ROWS, ConnectFourGame
from src.search import WIN_SCORE, SearchResult, SearchStats, alphabeta_search

DRAW_GRID_BOTTOM_UP: list[list[int]] = [
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
]


def _play_partial_grid(game: ConnectFourGame, target_grid: list[list[int]], move_limit: int) -> None:
    """Hedef tahta düzenini belirtilen hamle sayısına kadar erken bitiş kontrolüyle oynar."""
    heights = [0] * COLS
    for step in range(move_limit):
        if game.is_terminal():
            raise AssertionError(
                f"Oyun hedef hamle sayısına ({move_limit}) ulaşmadan {step}. hamlede sona erdi."
            )
        player = game.get_current_player()
        chosen = next(
            col
            for col in sorted(range(COLS), key=lambda c: heights[c])
            if heights[col] < ROWS and target_grid[heights[col]][col] == player
        )
        game.make_move(chosen)
        heights[chosen] += 1
        if step < move_limit - 1 and game.is_terminal():
            raise AssertionError(
                f"Hedef tahta kurulurken {step + 1}. hamlede erken oyun sonu oluştu."
            )

    if move_limit < ROWS * COLS and game.is_terminal():
        raise AssertionError(f"{move_limit}. hamle sonunda beklenmeyen erken oyun sonu oluştu.")
    if move_limit == ROWS * COLS and not game.is_draw():
        raise AssertionError("42. hamle sonunda beklenen beraberlik durumu oluşmadı.")


def test_alphabeta_exported_without_breaking_stage5_exports() -> None:
    expected = {
        "WIN_SCORE",
        "SearchStats",
        "SearchResult",
        "evaluate_board",
        "evaluate_terminal",
        "minimax_search",
        "alphabeta_search",
    }
    assert expected.issubset(set(search_pkg.__all__))


def test_alphabeta_depth_1_has_zero_cutoffs() -> None:
    game = ConnectFourGame()
    result = alphabeta_search(game, depth=1)

    assert isinstance(result, SearchResult)
    assert isinstance(result.stats, SearchStats)
    assert result.best_move == 3
    assert result.stats.visited_nodes == 8
    assert result.stats.evaluated_nodes == 7
    assert result.stats.cutoffs == 0
    assert result.stats.depth == 1
    assert result.stats.elapsed_time >= 0.0


@pytest.mark.parametrize("starting_player", [PLAYER_1, PLAYER_2])
def test_alphabeta_finds_immediate_winning_move_both_players(starting_player: int) -> None:
    game = ConnectFourGame(starting_player=starting_player)
    for col in (0, 6, 1, 6, 2, 5):
        game.make_move(col)

    result = alphabeta_search(game, depth=2)
    assert result.best_move == 3
    assert result.best_score == WIN_SCORE + 1


def test_alphabeta_blocks_immediate_opponent_threat() -> None:
    game = ConnectFourGame()
    for col in (0, 6, 1, 6, 2):
        game.make_move(col)

    assert game.get_current_player() == PLAYER_2
    result = alphabeta_search(game, depth=2)
    assert result.best_move == 3
    assert result.best_score > -WIN_SCORE


def test_alphabeta_prefers_faster_win_over_slower_win() -> None:
    game = ConnectFourGame()
    # Sütun 1 (daha erken taranır) 3 ply'de zorunlu kazanma (WIN_SCORE + 0),
    # sütun 6 ise 1 ply'de anlık kazanma (WIN_SCORE + 2) sağlar.
    for col in (6, 5, 6, 5, 2, 2, 3, 3, 6, 2):
        game.make_move(col)

    assert not game.is_terminal()
    assert game.get_current_player() == PLAYER_1

    # Sütun 1'in gerçekten 3 ply'de zorunlu kazanma verdiğini doğrula
    slower_branch = game.clone()
    slower_branch.make_move(1)
    assert not slower_branch.is_terminal()
    opp_reply = alphabeta_search(slower_branch, depth=2)
    assert opp_reply.best_score == -(WIN_SCORE + 0)

    result = alphabeta_search(game, depth=3)
    assert result.best_move == 6
    assert result.best_score == WIN_SCORE + 2


def test_alphabeta_detects_forced_loss_and_draw_move() -> None:
    loss_game = ConnectFourGame()
    for col in (1, 6, 2, 6, 3):
        loss_game.make_move(col)

    loss_result = alphabeta_search(loss_game, depth=2)
    assert loss_result.best_move is not None
    assert loss_result.best_score == -(WIN_SCORE + 0)

    draw_game = ConnectFourGame()
    _play_partial_grid(draw_game, DRAW_GRID_BOTTOM_UP, 41)
    last_open_col = draw_game.get_legal_moves()[0]

    draw_result = alphabeta_search(draw_game, depth=2)
    assert draw_result.best_move == last_open_col
    assert draw_result.best_score == 0
    assert draw_result.stats.cutoffs == 0


def test_alphabeta_on_already_terminal_game() -> None:
    game = ConnectFourGame()
    for col in (0, 0, 1, 1, 2, 2, 3):
        game.make_move(col)

    result = alphabeta_search(game, depth=3)
    assert result.best_move is None
    assert result.best_score == WIN_SCORE + 3
    assert result.stats.visited_nodes == 1
    assert result.stats.evaluated_nodes == 1
    assert result.stats.cutoffs == 0


def test_alphabeta_triggers_real_pruning_and_preserves_state() -> None:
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

    r1 = alphabeta_search(game, depth=3)
    r2 = alphabeta_search(game, depth=3)

    assert r1.stats.cutoffs > 0
    assert r1.best_move == r2.best_move
    assert r1.best_score == r2.best_score
    assert r1.stats.visited_nodes == r2.stats.visited_nodes
    assert r1.stats.cutoffs == r2.stats.cutoffs

    assert game.get_board_copy() == before_board
    assert game.get_current_player() == before_player
    assert game.get_status() is before_status
    assert game.get_winner() == before_winner
    assert game.get_move_count() == before_count
    assert game.get_last_move() == before_last
    assert game.get_legal_moves() == before_moves


def test_alphabeta_restores_game_state_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ConnectFourGame()
    for col in (3, 2, 4, 1):
        game.make_move(col)

    before_board = game.get_board_copy()
    before_player = game.get_current_player()
    before_count = game.get_move_count()
    before_last = game.get_last_move()

    def boom(_game: ConnectFourGame, _player: int) -> int:
        raise RuntimeError("Simüle edilmiş değerlendirme hatası")

    monkeypatch.setattr("src.search.alphabeta.evaluate_board", boom)
    with pytest.raises(RuntimeError, match="Simüle edilmiş değerlendirme hatası"):
        alphabeta_search(game, depth=3)

    assert game.get_board_copy() == before_board
    assert game.get_current_player() == before_player
    assert game.get_move_count() == before_count
    assert game.get_last_move() == before_last


@pytest.mark.parametrize("bad_depth", [0, -1, -5, True, False, None, 1.5, "2"])
def test_alphabeta_rejects_invalid_depth(bad_depth: object) -> None:
    game = ConnectFourGame()
    with pytest.raises(ValueError):
        alphabeta_search(game, depth=bad_depth)  # type: ignore[arg-type]


def test_alphabeta_module_isolation() -> None:
    forbidden = {"numpy", "pandas", "matplotlib", "pytest", "ga", "experiments", "ui"}
    source = Path("src/search/alphabeta.py").read_text(encoding="utf-8")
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
