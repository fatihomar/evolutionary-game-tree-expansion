"""Connect Four için derinlik sınırlı referans Minimax arama algoritması."""

import time

from src.game import ConnectFourGame

from .evaluator import evaluate_board, evaluate_terminal
from .stats import SearchResult, SearchStats


def _validate_depth(depth: object) -> int:
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError(f"Arama derinliği pozitif tam sayı olmalıdır: {depth!r}.")
    return depth


def _minimax(
    game: ConnectFourGame,
    remaining_depth: int,
    is_maximizing: bool,
    root_player: int,
    counters: list[int],
) -> int:
    counters[0] += 1  # ziyaret edilen düğümler

    if game.is_terminal():
        counters[1] += 1  # değerlendirilen düğümler
        return evaluate_terminal(game, root_player, remaining_depth)

    if remaining_depth == 0:
        counters[1] += 1  # değerlendirilen düğümler
        return evaluate_board(game, root_player)

    legal_moves = game.get_legal_moves()

    if is_maximizing:
        best_value: int | None = None
        for col in legal_moves:
            game.make_move(col)
            try:
                value = _minimax(game, remaining_depth - 1, False, root_player, counters)
            finally:
                game.undo_move()
            if best_value is None or value > best_value:
                best_value = value
        assert best_value is not None
        return best_value

    best_value = None
    for col in legal_moves:
        game.make_move(col)
        try:
            value = _minimax(game, remaining_depth - 1, True, root_player, counters)
        finally:
            game.undo_move()
        if best_value is None or value < best_value:
            best_value = value
    assert best_value is not None
    return best_value


def minimax_search(game: ConnectFourGame, depth: int) -> SearchResult:
    """Verilen oyun durumu için kök oyuncu bakış açısıyla Minimax araması yapar."""
    valid_depth = _validate_depth(depth)
    start_time = time.perf_counter()
    root_player = game.get_current_player()

    if game.is_terminal():
        terminal_score = evaluate_terminal(game, root_player, valid_depth)
        elapsed = time.perf_counter() - start_time
        stats = SearchStats(
            visited_nodes=1,
            evaluated_nodes=1,
            cutoffs=0,
            depth=valid_depth,
            elapsed_time=elapsed,
        )
        return SearchResult(best_move=None, best_score=terminal_score, stats=stats)

    # sayaçlar = [ziyaret edilen, değerlendirilen]; kök düğüm ziyaret edildi
    counters = [1, 0]
    best_move: int | None = None
    best_score: int | None = None

    for col in game.get_legal_moves():
        game.make_move(col)
        try:
            score = _minimax(game, valid_depth - 1, False, root_player, counters)
        finally:
            game.undo_move()

        if best_score is None or score > best_score:
            best_score = score
            best_move = col

    assert best_score is not None
    elapsed = time.perf_counter() - start_time
    stats = SearchStats(
        visited_nodes=counters[0],
        evaluated_nodes=counters[1],
        cutoffs=0,
        depth=valid_depth,
        elapsed_time=elapsed,
    )
    return SearchResult(best_move=best_move, best_score=best_score, stats=stats)
