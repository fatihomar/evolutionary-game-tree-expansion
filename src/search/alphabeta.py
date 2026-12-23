"""Connect Four için Fail-Soft Alpha-Beta Pruning arama algoritması."""

import time

from src.game import ConnectFourGame

from .evaluator import WIN_SCORE, evaluate_board, evaluate_terminal
from .move_ordering import MoveOrderer
from .stats import SearchResult, SearchStats


def _validate_depth(depth: object) -> int:
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError(f"Arama derinliği pozitif tam sayı olmalıdır: {depth!r}.")
    return depth


def _apply_move_ordering(
    game: ConnectFourGame,
    legal_moves: list[int],
    move_orderer: MoveOrderer | None,
) -> list[int]:
    """İsteğe bağlı MoveOrderer çıktısını permütasyon sözleşmesine göre doğrular."""
    if move_orderer is None:
        return legal_moves

    ordered = move_orderer(game, legal_moves.copy())
    if not isinstance(ordered, list):
        raise ValueError(f"MoveOrderer bir list döndürmelidir; alınan: {type(ordered).__name__}.")
    if len(ordered) != len(legal_moves):
        raise ValueError(
            f"MoveOrderer çıktı uzunluğu ({len(ordered)}) legal_moves uzunluğuyla ({len(legal_moves)}) eşleşmiyor."
        )
    if any(isinstance(col, bool) or not isinstance(col, int) for col in ordered):
        raise ValueError("MoveOrderer yalnızca tam sayı sütun indeksleri döndürmelidir.")
    if set(ordered) != set(legal_moves):
        raise ValueError("MoveOrderer çıktısı legal_moves listesinin tam bir permütasyonu olmalıdır.")
    return ordered


def _alphabeta(
    game: ConnectFourGame,
    remaining_depth: int,
    alpha: int,
    beta: int,
    is_maximizing: bool,
    root_player: int,
    counters: list[int],
    move_orderer: MoveOrderer | None,
) -> int:
    counters[0] += 1  # ziyaret edilen düğümler

    if game.is_terminal():
        counters[1] += 1  # değerlendirilen düğümler
        return evaluate_terminal(game, root_player, remaining_depth)

    if remaining_depth == 0:
        counters[1] += 1  # değerlendirilen düğümler
        return evaluate_board(game, root_player)

    legal_moves = _apply_move_ordering(game, game.get_legal_moves(), move_orderer)
    last_idx = len(legal_moves) - 1

    if is_maximizing:
        best_value: int | None = None
        for idx, col in enumerate(legal_moves):
            game.make_move(col)
            try:
                value = _alphabeta(
                    game,
                    remaining_depth - 1,
                    alpha,
                    beta,
                    False,
                    root_player,
                    counters,
                    move_orderer,
                )
            finally:
                game.undo_move()

            if best_value is None or value > best_value:
                best_value = value
            if best_value > alpha:
                alpha = best_value
            if alpha >= beta:
                # Yalnızca incelenmeden atlanan en az bir kardeş hamle varsa gerçek budama sayılır
                if idx < last_idx:
                    counters[2] += 1  # budama sayısı
                break
        assert best_value is not None
        return best_value

    best_value = None
    for idx, col in enumerate(legal_moves):
        game.make_move(col)
        try:
            value = _alphabeta(
                game,
                remaining_depth - 1,
                alpha,
                beta,
                True,
                root_player,
                counters,
                move_orderer,
            )
        finally:
            game.undo_move()

        if best_value is None or value < best_value:
            best_value = value
        if best_value < beta:
            beta = best_value
        if alpha >= beta:
            # Yalnızca incelenmeden atlanan en az bir kardeş hamle varsa gerçek budama sayılır
            if idx < last_idx:
                counters[2] += 1  # budama sayısı
            break
    assert best_value is not None
    return best_value


def alphabeta_search(
    game: ConnectFourGame,
    depth: int,
    move_orderer: MoveOrderer | None = None,
) -> SearchResult:
    """Verilen oyun durumu için Fail-Soft Alpha-Beta Pruning araması yapar."""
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

    # Başlangıç sınırları tüm olası terminal puanlarının kesinlikle dışında tutulur
    bound = WIN_SCORE + valid_depth + 1
    alpha = -bound
    beta = bound
    # sayaçlar = [ziyaret edilen, değerlendirilen, budama]; kök düğüm ziyaret edildi
    counters = [1, 0, 0]
    best_move: int | None = None
    best_score: int | None = None

    ordered_moves = _apply_move_ordering(game, game.get_legal_moves(), move_orderer)
    for col in ordered_moves:
        game.make_move(col)
        try:
            score = _alphabeta(
                game,
                valid_depth - 1,
                alpha,
                beta,
                False,
                root_player,
                counters,
                move_orderer,
            )
        finally:
            game.undo_move()

        if best_score is None or score > best_score:
            best_score = score
            best_move = col
        if best_score > alpha:
            alpha = best_score

    assert best_score is not None
    elapsed = time.perf_counter() - start_time
    stats = SearchStats(
        visited_nodes=counters[0],
        evaluated_nodes=counters[1],
        cutoffs=counters[2],
        depth=valid_depth,
        elapsed_time=elapsed,
    )
    return SearchResult(best_move=best_move, best_score=best_score, stats=stats)
