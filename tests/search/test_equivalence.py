"""Minimax ve Alpha-Beta Pruning arasında Search Equivalence testleri."""

import pytest

from src.game import COLS, PLAYER_1, PLAYER_2, ROWS, ConnectFourGame
from src.search import alphabeta_search, minimax_search

DRAW_GRID_BOTTOM_UP: list[list[int]] = [
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
    [1, 1, 2, 2, 1, 1, 2],
    [2, 2, 1, 1, 2, 2, 1],
]

TEST_POSITIONS: list[tuple[str, int, int, tuple[int, ...]]] = [
    ("empty_p1", PLAYER_1, PLAYER_1, ()),
    ("opening_p2", PLAYER_1, PLAYER_2, (3,)),
    ("early_p1", PLAYER_1, PLAYER_1, (3, 3, 2, 4)),
    ("midgame_p1", PLAYER_1, PLAYER_1, (3, 3, 2, 4, 2, 5)),
    ("midgame_p2", PLAYER_1, PLAYER_2, (3, 2, 3, 2, 4, 5, 1)),
    ("immediate_win_p1", PLAYER_1, PLAYER_1, (0, 6, 1, 6, 2, 5)),
    ("immediate_win_p2", PLAYER_2, PLAYER_2, (0, 6, 1, 6, 2, 5)),
    ("block_threat_p2", PLAYER_1, PLAYER_2, (0, 6, 1, 6, 2)),
    ("forced_loss_p2", PLAYER_1, PLAYER_2, (1, 6, 2, 6, 3)),
]


def _build_game(
    name: str,
    starting_player: int,
    expected_player: int,
    moves: tuple[int, ...],
) -> ConnectFourGame:
    game = ConnectFourGame(starting_player=starting_player)
    for idx, col in enumerate(moves, start=1):
        if game.is_terminal():
            raise AssertionError(
                f"'{name}' konumu tamamlanmadan {idx - 1}. hamlede erken sona erdi."
            )
        game.make_move(col)
        if game.is_terminal():
            raise AssertionError(
                f"'{name}' konumunda {idx}. hamlede beklenmeyen erken bitiş oluştu."
            )
    assert game.get_current_player() == expected_player, (
        f"'{name}' için beklenen oyuncu {expected_player}, bulunan {game.get_current_player()}."
    )
    return game


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize(("name", "starting_player", "expected_player", "moves"), TEST_POSITIONS)
def test_search_equivalence_best_score_and_node_bounds(
    name: str,
    starting_player: int,
    expected_player: int,
    moves: tuple[int, ...],
    depth: int,
) -> None:
    base_game = _build_game(name, starting_player, expected_player, moves)
    mm_game = base_game.clone()
    ab_game = base_game.clone()

    mm_res = minimax_search(mm_game, depth=depth)
    ab_res = alphabeta_search(ab_game, depth=depth)

    # Search Equivalence: aynı derinlik, değerlendirici ve koşullarda best_score kesinlikle eşit olmalıdır
    assert ab_res.best_score == mm_res.best_score, f"Skor uyuşmazlığı ({name}, depth={depth})"
    assert ab_res.stats.visited_nodes <= mm_res.stats.visited_nodes
    assert ab_res.stats.evaluated_nodes <= mm_res.stats.evaluated_nodes
    assert ab_res.stats.depth == mm_res.stats.depth == depth
    assert mm_res.stats.cutoffs == 0
    assert ab_res.stats.cutoffs >= 0

    if depth == 1:
        assert ab_res.stats.cutoffs == 0
        assert ab_res.stats.visited_nodes == mm_res.stats.visited_nodes


def test_search_equivalence_depth_4_and_actual_pruning() -> None:
    base_game = _build_game("midgame_p1", PLAYER_1, PLAYER_1, (3, 3, 2, 4, 2, 5))
    mm_res = minimax_search(base_game.clone(), depth=4)
    ab_res = alphabeta_search(base_game.clone(), depth=4)

    assert ab_res.best_score == mm_res.best_score
    assert ab_res.stats.cutoffs > 0
    assert ab_res.stats.visited_nodes < mm_res.stats.visited_nodes
    assert ab_res.stats.evaluated_nodes < mm_res.stats.evaluated_nodes


@pytest.mark.parametrize("move_limit", [40, 41, 42])
def test_search_equivalence_endgame_and_draw_positions(move_limit: int) -> None:
    game = ConnectFourGame()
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
            if heights[col] < ROWS and DRAW_GRID_BOTTOM_UP[heights[col]][col] == player
        )
        game.make_move(chosen)
        heights[chosen] += 1
        if step < move_limit - 1 and game.is_terminal():
            raise AssertionError(
                f"Oyun sonu konumu kurulurken {step + 1}. hamlede erken oyun sonu oluştu."
            )

    if move_limit < ROWS * COLS and game.is_terminal():
        raise AssertionError(f"{move_limit}. hamle sonunda beklenmeyen erken bitiş oluştu.")
    if move_limit == ROWS * COLS:
        assert game.is_draw() is True

    mm_res = minimax_search(game.clone(), depth=3)
    ab_res = alphabeta_search(game.clone(), depth=3)

    assert ab_res.best_score == mm_res.best_score
    assert ab_res.stats.visited_nodes <= mm_res.stats.visited_nodes
    assert ab_res.stats.evaluated_nodes <= mm_res.stats.evaluated_nodes
