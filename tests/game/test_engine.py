"""ConnectFourGame sınıfı ve API sözleşmesi birim testleri."""

import ast
import inspect
from pathlib import Path

import pytest

import src.game as game_pkg
from src.game import (
    COLS,
    CONNECT_N,
    EMPTY,
    PLAYER_1,
    PLAYER_2,
    ROWS,
    ColumnFullError,
    ConnectFourGame,
    EmptyHistoryError,
    GameEngineError,
    GameOverError,
    GameStatus,
    InvalidColumnError,
    InvalidCoordinateError,
)

DRAW_GRID_BOTTOM_UP: list[list[int]] = [
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
]


def _play_grid_bottom_up(game: ConnectFourGame, target_grid: list[list[int]]) -> None:
    """Hedef tahta düzenini kurallara uygun sıra değişimiyle oynar."""
    heights = [0] * COLS
    for _ in range(ROWS * COLS):
        player = game.get_current_player()
        chosen = next(
            col
            for col in sorted(range(COLS), key=lambda c: heights[c])
            if heights[col] < ROWS and target_grid[heights[col]][col] == player
        )
        game.make_move(chosen)
        heights[chosen] += 1


def test_public_exports_and_api_contract() -> None:
    expected_exports = {
        "ROWS",
        "COLS",
        "CONNECT_N",
        "EMPTY",
        "PLAYER_1",
        "PLAYER_2",
        "GameStatus",
        "ConnectFourGame",
        "GameEngineError",
        "InvalidColumnError",
        "ColumnFullError",
        "InvalidCoordinateError",
        "GameOverError",
        "EmptyHistoryError",
    }
    assert set(game_pkg.__all__) == expected_exports
    assert "Board" not in game_pkg.__all__

    expected_methods = {
        "reset",
        "get_legal_moves",
        "is_valid_move",
        "make_move",
        "undo_move",
        "clone",
        "get_cell",
        "get_board_copy",
        "get_current_player",
        "get_status",
        "get_winner",
        "is_terminal",
        "is_draw",
        "get_move_count",
        "get_last_move",
    }
    actual_methods = {
        name
        for name, _ in inspect.getmembers(ConnectFourGame, predicate=inspect.isfunction)
        if not name.startswith("_")
    }
    assert actual_methods == expected_methods
    assert (ROWS, COLS, CONNECT_N, EMPTY, PLAYER_1, PLAYER_2) == (6, 7, 4, 0, 1, 2)


def test_initial_state_and_reset() -> None:
    game = ConnectFourGame()
    assert game.get_current_player() == PLAYER_1
    assert game.get_status() is GameStatus.IN_PROGRESS
    assert game.get_winner() == EMPTY
    assert game.is_terminal() is False
    assert game.is_draw() is False
    assert game.get_move_count() == 0
    assert game.get_last_move() is None
    assert game.get_legal_moves() == [0, 1, 2, 3, 4, 5, 6]

    game.make_move(3)
    game.make_move(4)
    game.reset(starting_player=PLAYER_2)

    assert game.get_current_player() == PLAYER_2
    assert game.get_move_count() == 0
    assert game.get_last_move() is None
    assert game.get_cell(5, 3) == EMPTY
    assert game.get_status() is GameStatus.IN_PROGRESS


def test_turn_alternation_and_legal_moves() -> None:
    game = ConnectFourGame()
    assert game.make_move(0) == (5, 0)
    assert game.get_current_player() == PLAYER_2
    assert game.get_last_move() == (5, 0)

    assert game.make_move(0) == (4, 0)
    assert game.get_current_player() == PLAYER_1
    assert game.get_move_count() == 2

    for _ in range(4):
        game.make_move(0)

    assert game.is_valid_move(0) is False
    assert game.get_legal_moves() == [1, 2, 3, 4, 5, 6]


def test_win_check_skipped_before_seventh_move(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ConnectFourGame()
    calls: list[tuple[int, int]] = []
    original_check = game._board.check_win_at

    def tracked_check(row: int, col: int) -> bool:
        calls.append((row, col))
        return original_check(row, col)

    monkeypatch.setattr(game._board, "check_win_at", tracked_check)

    # P1: 0,1,2,3 (7. hamlede kazanır); P2: 0,1,2
    moves = [0, 0, 1, 1, 2, 2, 3]
    for step, col in enumerate(moves, start=1):
        game.make_move(col)
        if step < 7:
            assert len(calls) == 0
        else:
            assert len(calls) == 1

    assert game.get_status() is GameStatus.WIN_PLAYER_1
    assert game.get_winner() == PLAYER_1
    assert game.is_terminal() is True
    assert game.is_draw() is False
    assert game.get_current_player() == PLAYER_1
    assert game.get_legal_moves() == []


def test_draw_at_move_42_and_undo_from_draw() -> None:
    game = ConnectFourGame()
    _play_grid_bottom_up(game, DRAW_GRID_BOTTOM_UP)

    assert game.get_move_count() == 42
    assert game.get_status() is GameStatus.DRAW
    assert game.is_draw() is True
    assert game.is_terminal() is True
    assert game.get_winner() == EMPTY
    assert game.get_legal_moves() == []
    assert game.get_current_player() == PLAYER_2

    undone = game.undo_move()
    assert undone[0] == 0
    assert game.get_move_count() == 41
    assert game.get_status() is GameStatus.IN_PROGRESS
    assert game.is_draw() is False
    assert game.is_terminal() is False
    assert game.get_current_player() == PLAYER_2
    assert len(game.get_legal_moves()) == 1


def test_undo_move_restores_full_state_after_win() -> None:
    game = ConnectFourGame()
    for col in (0, 0, 1, 1, 2, 2):
        game.make_move(col)

    before_board = game.get_board_copy()
    before_last = game.get_last_move()

    win_pos = game.make_move(3)
    assert win_pos == (5, 3)
    assert game.is_terminal() is True
    assert game.get_winner() == PLAYER_1

    undone = game.undo_move()
    assert undone == (5, 3)
    assert game.get_board_copy() == before_board
    assert game.get_current_player() == PLAYER_1
    assert game.get_status() is GameStatus.IN_PROGRESS
    assert game.get_winner() == EMPTY
    assert game.is_terminal() is False
    assert game.get_move_count() == 6
    assert game.get_last_move() == before_last
    assert game.get_legal_moves() == [0, 1, 2, 3, 4, 5, 6]


def test_clone_and_board_copy_independence() -> None:
    game = ConnectFourGame()
    for col in (3, 3, 2, 4):
        game.make_move(col)

    board_copy = game.get_board_copy()
    board_copy[5][3] = EMPTY
    assert game.get_cell(5, 3) == PLAYER_1

    cloned = game.clone()
    cloned.make_move(2)
    cloned.make_move(5)

    assert game.get_move_count() == 4
    assert game.get_current_player() == PLAYER_1
    assert game.get_cell(4, 2) == EMPTY
    assert cloned.get_move_count() == 6
    assert cloned.get_cell(4, 2) == PLAYER_1

    cloned.undo_move()
    assert game.get_move_count() == 4


def test_search_tree_simulation_with_make_and_undo() -> None:
    game = ConnectFourGame()
    for col in (3, 3, 2, 4, 2, 5):
        game.make_move(col)

    initial_board = game.get_board_copy()
    initial_player = game.get_current_player()
    initial_count = game.get_move_count()
    initial_last = game.get_last_move()

    def traverse(state: ConnectFourGame, depth: int) -> int:
        if depth == 0 or state.is_terminal():
            return 1
        visited = 1
        for col in state.get_legal_moves():
            state.make_move(col)
            visited += traverse(state, depth - 1)
            state.undo_move()
            # Alpha-Beta budaması benzetimi: erken çıkışta da geri alma tamamlanmış olur
            if depth == 2 and col == 3:
                break
        return visited

    nodes = traverse(game, 3)
    assert nodes > 100
    assert game.get_board_copy() == initial_board
    assert game.get_current_player() == initial_player
    assert game.get_move_count() == initial_count
    assert game.get_last_move() == initial_last
    assert game.get_status() is GameStatus.IN_PROGRESS
    assert game.get_winner() == EMPTY


def test_game_module_has_zero_external_or_upper_layer_dependencies() -> None:
    forbidden = {"numpy", "pandas", "matplotlib", "pytest", "search", "ga", "experiments", "ui"}
    game_dir = Path("src/game")
    for py_file in game_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                assert parts.isdisjoint(forbidden)
