"""Board sınıfı birim testleri."""

import pytest

from src.game.board import Board
from src.game.constants import COLS, EMPTY, PLAYER_1, PLAYER_2, ROWS
from src.game.exceptions import ColumnFullError, InvalidColumnError, InvalidCoordinateError


def test_initial_board_state_and_no_move_count() -> None:
    board = Board()
    grid = board.get_grid_copy()

    assert len(grid) == ROWS
    assert all(len(row) == COLS for row in grid)
    assert all(cell == EMPTY for row in grid for cell in row)
    assert board.get_available_columns() == [0, 1, 2, 3, 4, 5, 6]
    assert all(board.get_column_height(col) == 0 for col in range(COLS))
    assert not hasattr(board, "move_count")
    assert not hasattr(board, "_move_count")


def test_gravity_and_column_heights() -> None:
    board = Board()

    for step, expected_row in enumerate(range(ROWS - 1, -1, -1), start=1):
        player = PLAYER_1 if step % 2 == 1 else PLAYER_2
        row = board.drop_disc(3, player)
        assert row == expected_row
        assert board.get_cell(row, 3) == player
        assert board.get_column_height(3) == step

    assert board.is_column_full(3) is True
    assert 3 not in board.get_available_columns()
    with pytest.raises(ColumnFullError):
        board.drop_disc(3, PLAYER_1)


def test_remove_top_disc_only_and_empty_column_error() -> None:
    board = Board()
    board.drop_disc(2, PLAYER_1)
    board.drop_disc(2, PLAYER_2)

    removed_row = board.remove_top_disc(2)
    assert removed_row == 4
    assert board.get_cell(4, 2) == EMPTY
    assert board.get_cell(5, 2) == PLAYER_1
    assert board.get_column_height(2) == 1

    removed_bottom = board.remove_top_disc(2)
    assert removed_bottom == 5
    assert board.get_cell(5, 2) == EMPTY
    assert board.get_column_height(2) == 0

    with pytest.raises(ValueError):
        board.remove_top_disc(2)


@pytest.mark.parametrize("player", [PLAYER_1, PLAYER_2])
def test_horizontal_win_both_players(player: int) -> None:
    board = Board()
    for col in (0, 1, 2):
        row = board.drop_disc(col, player)
        assert board.check_win_at(row, col) is False
    win_row = board.drop_disc(3, player)
    assert board.check_win_at(win_row, 3) is True


@pytest.mark.parametrize("player", [PLAYER_1, PLAYER_2])
def test_vertical_win_at_edges(player: int) -> None:
    for edge_col in (0, 6):
        board = Board()
        for _ in range(3):
            row = board.drop_disc(edge_col, player)
            assert board.check_win_at(row, edge_col) is False
        win_row = board.drop_disc(edge_col, player)
        assert win_row == 2
        assert board.check_win_at(win_row, edge_col) is True


@pytest.mark.parametrize("player", [PLAYER_1, PLAYER_2])
def test_positive_diagonal_win_both_players(player: int) -> None:
    other = PLAYER_2 if player == PLAYER_1 else PLAYER_1
    board = Board()

    board.drop_disc(0, player)
    board.drop_disc(1, other)
    board.drop_disc(1, player)
    for _ in range(2):
        board.drop_disc(2, other)
    board.drop_disc(2, player)
    for _ in range(3):
        board.drop_disc(3, other)
    win_row = board.drop_disc(3, player)

    assert win_row == 2
    assert board.check_win_at(win_row, 3) is True


@pytest.mark.parametrize("player", [PLAYER_1, PLAYER_2])
def test_negative_diagonal_win_both_players(player: int) -> None:
    other = PLAYER_2 if player == PLAYER_1 else PLAYER_1
    board = Board()

    board.drop_disc(6, player)
    board.drop_disc(5, other)
    board.drop_disc(5, player)
    for _ in range(2):
        board.drop_disc(4, other)
    board.drop_disc(4, player)
    for _ in range(3):
        board.drop_disc(3, other)
    win_row = board.drop_disc(3, player)

    assert win_row == 2
    assert board.check_win_at(win_row, 3) is True


@pytest.mark.parametrize(
    ("setup_cols", "bridge_col"),
    [
        ((0, 1, 3, 4), 2),
        ((0, 1, 2, 4, 5), 3),
        ((0, 1, 2, 4, 5, 6), 3),
    ],
)
def test_overline_wins_five_six_seven_in_a_row(setup_cols: tuple[int, ...], bridge_col: int) -> None:
    board = Board()
    for col in setup_cols:
        board.drop_disc(col, PLAYER_1)
    row = board.drop_disc(bridge_col, PLAYER_1)
    assert board.check_win_at(row, bridge_col) is True


def test_no_false_positive_wins() -> None:
    board = Board()
    assert board.check_win_at(5, 3) is False

    # Kesintili hat: XX_XX
    for col in (0, 1, 3, 4):
        board.drop_disc(col, PLAYER_1)
    assert board.check_win_at(5, 0) is False
    assert board.check_win_at(5, 4) is False

    # Karışık oyuncular: 1, 1, 2, 1, 1
    board.drop_disc(2, PLAYER_2)
    assert board.check_win_at(5, 2) is False
    assert board.check_win_at(5, 1) is False


def test_grid_copy_and_clone_independence() -> None:
    board = Board()
    board.drop_disc(3, PLAYER_1)

    grid_copy = board.get_grid_copy()
    grid_copy[5][3] = PLAYER_2
    assert board.get_cell(5, 3) == PLAYER_1

    cloned = board.clone()
    cloned.drop_disc(3, PLAYER_2)
    cloned.drop_disc(0, PLAYER_1)

    assert board.get_column_height(3) == 1
    assert board.get_column_height(0) == 0
    assert board.get_cell(4, 3) == EMPTY
    assert cloned.get_column_height(3) == 2
    assert cloned.get_cell(4, 3) == PLAYER_2


def test_board_validation_rejects_bad_columns_and_coords() -> None:
    board = Board()
    for bad_col in (-1, 7, True, False, None, "0", 1.5):
        assert board.is_valid_column(bad_col) is False
        with pytest.raises(InvalidColumnError):
            board.drop_disc(bad_col, PLAYER_1)  # type: ignore[arg-type]

    for bad_row, bad_col in ((-1, 0), (6, 0), (0, -1), (0, 7), (True, 0), (0, False)):
        with pytest.raises(InvalidCoordinateError):
            board.get_cell(bad_row, bad_col)  # type: ignore[arg-type]
