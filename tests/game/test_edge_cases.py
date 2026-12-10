"""Connect Four oyun motoru sınır durumları ve istisna testleri."""

import pytest

from src.game import (
    COLS,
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


@pytest.mark.parametrize("bad_col", [-1, -5, 7, 100, None, True, False, 1.5, "3", [0]])
def test_invalid_column_input_and_no_state_corruption(bad_col: object) -> None:
    game = ConnectFourGame()
    game.make_move(3)
    before = game.get_board_copy()

    assert game.is_valid_move(bad_col) is False
    with pytest.raises(InvalidColumnError) as exc_info:
        game.make_move(bad_col)  # type: ignore[arg-type]

    assert isinstance(exc_info.value, GameEngineError)
    assert isinstance(exc_info.value, ValueError)
    assert game.get_board_copy() == before
    assert game.get_move_count() == 1
    assert game.get_current_player() == PLAYER_2


def test_full_column_raises_without_mutating_state() -> None:
    game = ConnectFourGame()
    for _ in range(ROWS):
        game.make_move(1)

    before = game.get_board_copy()
    before_player = game.get_current_player()

    assert game.is_valid_move(1) is False
    with pytest.raises(ColumnFullError) as exc_info:
        game.make_move(1)

    assert isinstance(exc_info.value, GameEngineError)
    assert isinstance(exc_info.value, ValueError)
    assert game.get_board_copy() == before
    assert game.get_current_player() == before_player
    assert game.get_move_count() == ROWS


def test_move_after_game_over_raises_game_over_error() -> None:
    game = ConnectFourGame()
    for col in (0, 0, 1, 1, 2, 2, 3):
        game.make_move(col)

    before = game.get_board_copy()
    assert game.is_valid_move(4) is False
    assert game.is_valid_move(-1) is False

    with pytest.raises(GameOverError) as exc_info:
        game.make_move(4)

    assert isinstance(exc_info.value, GameEngineError)
    assert isinstance(exc_info.value, RuntimeError)
    assert game.get_board_copy() == before
    assert game.get_move_count() == 7


@pytest.mark.parametrize(
    ("row", "col"),
    [(-1, 0), (6, 0), (0, -1), (0, 7), (True, 0), (0, False), (None, 0), ("0", 1), (1.0, 2)],
)
def test_invalid_coordinates_in_get_cell(row: object, col: object) -> None:
    game = ConnectFourGame()
    with pytest.raises(InvalidCoordinateError) as exc_info:
        game.get_cell(row, col)  # type: ignore[arg-type]

    assert isinstance(exc_info.value, GameEngineError)
    assert isinstance(exc_info.value, ValueError)


def test_undo_on_empty_board_raises_empty_history_error() -> None:
    game = ConnectFourGame()
    with pytest.raises(EmptyHistoryError) as exc_info:
        game.undo_move()

    assert isinstance(exc_info.value, GameEngineError)
    assert isinstance(exc_info.value, RuntimeError)
    assert game.get_move_count() == 0
    assert game.get_status() is GameStatus.IN_PROGRESS


@pytest.mark.parametrize("bad_player", [0, 3, -1, True, False, None, "1"])
def test_invalid_starting_player_rejected(bad_player: object) -> None:
    with pytest.raises(ValueError):
        ConnectFourGame(starting_player=bad_player)  # type: ignore[arg-type]

    game = ConnectFourGame()
    with pytest.raises(ValueError):
        game.reset(starting_player=bad_player)  # type: ignore[arg-type]


def test_move_42_win_takes_priority_over_draw() -> None:
    win42_grid_bottom_up = [
        [1, 1, 2, 2, 1, 1, 2],
        [2, 2, 1, 1, 2, 2, 1],
        [1, 1, 2, 2, 1, 1, 2],
        [2, 2, 1, 1, 2, 2, 1],
        [1, 1, 2, 2, 1, 1, 2],
        [1, 1, 1, 2, 2, 2, 2],
    ]
    game = ConnectFourGame()
    heights = [0] * COLS

    for step in range(42):
        player = game.get_current_player()
        chosen = None
        for col in sorted(range(COLS), key=lambda c: heights[c]):
            if col == 6 and heights[col] == 5 and step < 41:
                continue
            if heights[col] < ROWS and win42_grid_bottom_up[heights[col]][col] == player:
                chosen = col
                break
        assert chosen is not None
        game.make_move(chosen)
        heights[chosen] += 1
        if step < 41:
            assert game.is_terminal() is False

    assert game.get_move_count() == 42
    assert game.get_status() is GameStatus.WIN_PLAYER_2
    assert game.get_winner() == PLAYER_2
    assert game.is_terminal() is True
    assert game.is_draw() is False
    assert game.get_legal_moves() == []


def test_simultaneous_multi_direction_win() -> None:
    game = ConnectFourGame()
    # (5,3) hamlesiyle hem yatay (5,0..3) hem pozitif çapraz (5,3)-(4,4)-(3,5)-(2,6) kazanma
    exact_seq = [
        0, 4,
        1, 5,
        2, 5,
        4, 6,
        5, 6,
        0, 6,
        6, 0,
        3,
    ]
    for col in exact_seq[:-1]:
        game.make_move(col)
        assert game.is_terminal() is False

    game.make_move(exact_seq[-1])
    assert game.get_status() is GameStatus.WIN_PLAYER_1
    assert game.get_winner() == PLAYER_1
    assert game.is_terminal() is True


def test_short_corner_diagonals_do_not_trigger_win() -> None:
    game = ConnectFourGame()
    # Sağ alt köşede 3'lü kısa çapraz: (5,4), (4,5), (3,6)
    for col in (4, 5, 5, 6, 0, 6, 6):
        game.make_move(col)

    assert game.get_cell(5, 4) == PLAYER_1
    assert game.get_cell(4, 5) == PLAYER_1
    assert game.get_cell(3, 6) == PLAYER_1
    assert game.is_terminal() is False
    assert game.get_winner() == EMPTY


def test_determinism_identical_sequences() -> None:
    moves = [3, 3, 2, 4, 2, 2, 1, 5, 4, 1, 0]
    g1 = ConnectFourGame()
    g2 = ConnectFourGame()

    for col in moves:
        assert g1.make_move(col) == g2.make_move(col)

    assert g1.get_board_copy() == g2.get_board_copy()
    assert g1.get_legal_moves() == g2.get_legal_moves()
    assert g1.get_status() is g2.get_status()
    assert g1.get_winner() == g2.get_winner()
    assert g1.get_current_player() == g2.get_current_player()
    assert g1.get_last_move() == g2.get_last_move()
