"""Stateless game replay and search service for the EvoSearch AI Web UI.

Strictly consumes public APIs of ``src.game`` and ``src.experiments.runner``
without modifying any teammate modules or writing files during live gameplay.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import lru_cache
from typing import Final

from src.experiments.runner import (
    ALGORITHMS,
    FROZEN_GA_TRAINING_SEED,
    SingleRunOutcome,
    load_frozen_ga_weights,
    run_single_configuration,
    verify_outcome_against_minimax,
)
from src.game import (
    COLS,
    CONNECT_N,
    EMPTY,
    ROWS,
    ColumnFullError,
    ConnectFourGame,
    GameOverError,
    InvalidColumnError,
)
from src.search import MoveOrderingWeights

LIVE_RANDOM_ORDERING_SEED: Final[int] = 7001
MIN_DEPTH: Final[int] = 1
MAX_DEPTH: Final[int] = 4

_WIN_DIRECTIONS: Final[tuple[tuple[int, int], ...]] = (
    (0, 1),   # horizontal
    (1, 0),   # vertical
    (1, 1),   # diagonal down-right
    (1, -1),  # diagonal down-left
)


class InvalidGameRequestError(ValueError):
    """Raised when a client supplies an illegal move history or invalid search parameters."""


@lru_cache(maxsize=1)
def get_frozen_ga_weights() -> MoveOrderingWeights:
    """Load the verified Stage 8.D frozen GA weights once without falling back to handcrafted."""
    return load_frozen_ga_weights(verify_documented_d2_seed101=True)


def validate_depth(depth: object) -> int:
    """Strictly validate search depth in [1, 4], rejecting bools and floats."""
    if isinstance(depth, bool) or not isinstance(depth, int):
        raise InvalidGameRequestError("Arama derinliği 1 ile 4 arasında tam sayı olmalıdır.")
    if depth < MIN_DEPTH or depth > MAX_DEPTH:
        raise InvalidGameRequestError(
            f"Arama derinliği {MIN_DEPTH} ile {MAX_DEPTH} arasında olmalıdır (gelen: {depth})."
        )
    return depth


def validate_algorithm(algorithm: object) -> str:
    """Validate that algorithm is one of the 6 canonical Stage 9 identifiers."""
    if not isinstance(algorithm, str) or algorithm not in ALGORITHMS:
        raise InvalidGameRequestError(
            f"Geçersiz algoritma: {algorithm!r}. Desteklenenler: {', '.join(ALGORITHMS)}."
        )
    return algorithm


def replay_game(moves: Sequence[object]) -> tuple[ConnectFourGame, list[int]]:
    """Replay a move sequence on a brand-new ConnectFourGame with strict validation."""
    if len(moves) > ROWS * COLS:
        raise InvalidGameRequestError(
            f"Hamle geçmişi en fazla {ROWS * COLS} hamle içerebilir."
        )

    game = ConnectFourGame()
    validated: list[int] = []

    for index, raw_col in enumerate(moves):
        if isinstance(raw_col, bool) or not isinstance(raw_col, int):
            raise InvalidGameRequestError(
                f"{index + 1}. hamle geçersiz türde sütun içeriyor: {raw_col!r}."
            )
        if raw_col < 0 or raw_col >= COLS:
            raise InvalidGameRequestError(
                f"{index + 1}. hamle geçersiz sütun ({raw_col}); 0..{COLS - 1} aralığında olmalıdır."
            )
        try:
            game.make_move(raw_col)
        except GameOverError as exc:
            raise InvalidGameRequestError(
                f"{index + 1}. hamle reddedildi: oyun daha önce sona ermiş."
            ) from exc
        except ColumnFullError as exc:
            raise InvalidGameRequestError(
                f"{index + 1}. hamle reddedildi: {raw_col + 1}. sütun tamamen dolu."
            ) from exc
        except InvalidColumnError as exc:
            raise InvalidGameRequestError(
                f"{index + 1}. hamle reddedildi: geçersiz sütun ({raw_col})."
            ) from exc
        validated.append(raw_col)

    return game, validated


def derive_position_id(game: ConnectFourGame) -> str:
    """Compute a deterministic identifier for the current board and active player."""
    board = game.get_board_copy()
    flat = "".join(str(cell) for row in board for cell in row)
    active = 0 if game.is_terminal() else game.get_current_player()
    digest = hashlib.sha256(f"{flat}:p{active}".encode("utf-8")).hexdigest()[:12]
    return f"live_{digest}"


def derive_winning_cells(game: ConnectFourGame) -> list[dict[str, int]]:
    """Derive 4+ connected winning coordinates around the last move without modifying src.game."""
    winner = game.get_winner()
    last_move = game.get_last_move()
    if winner == EMPTY or last_move is None:
        return []

    board = game.get_board_copy()
    last_row, last_col = last_move
    if board[last_row][last_col] != winner:
        return []

    winning: dict[tuple[int, int], dict[str, int]] = {}
    for dr, dc in _WIN_DIRECTIONS:
        line: list[tuple[int, int]] = [(last_row, last_col)]
        for step in (1, -1):
            r = last_row + dr * step
            c = last_col + dc * step
            while 0 <= r < ROWS and 0 <= c < COLS and board[r][c] == winner:
                line.append((r, c))
                r += dr * step
                c += dc * step
        if len(line) >= CONNECT_N:
            for r, c in line:
                winning[(r, c)] = {"row": r, "col": c}

    return [winning[key] for key in sorted(winning.keys())]


def serialize_game_state(game: ConnectFourGame, moves: list[int]) -> dict[str, object]:
    """Serialize a ConnectFourGame into the canonical JSON payload for the frontend."""
    terminal = game.is_terminal()
    winner_raw = game.get_winner()
    last_move_raw = game.get_last_move()

    return {
        "board": game.get_board_copy(),
        "moves": list(moves),
        "move_count": game.get_move_count(),
        "legal_moves": game.get_legal_moves(),
        "last_move": (
            {"row": last_move_raw[0], "col": last_move_raw[1]}
            if last_move_raw is not None
            else None
        ),
        "status": game.get_status().value,
        "winner": None if winner_raw == EMPTY else winner_raw,
        "is_terminal": terminal,
        "is_draw": game.is_draw(),
        "next_player": None if terminal else game.get_current_player(),
        "winning_cells": derive_winning_cells(game),
        "position_id": derive_position_id(game),
    }


def run_live_algorithm(
    game: ConnectFourGame,
    *,
    algorithm: str,
    depth: int,
    run_id: str,
    position_id: str,
) -> SingleRunOutcome:
    """Execute one algorithm on a non-terminal position via src.experiments.runner."""
    valid_algo = validate_algorithm(algorithm)
    valid_depth = validate_depth(depth)

    if game.is_terminal():
        raise InvalidGameRequestError("Oyun sona erdi; bitmiş tahtada arama yapılamaz.")

    ordering_seed = LIVE_RANDOM_ORDERING_SEED if valid_algo == "random_ordering" else None
    training_seed = FROZEN_GA_TRAINING_SEED if valid_algo == "ga_frozen" else None
    ga_weights = get_frozen_ga_weights() if valid_algo == "ga_frozen" else None

    return run_single_configuration(
        game,
        algorithm=valid_algo,
        depth=valid_depth,
        run_id=run_id,
        position_id=position_id,
        phase="live",
        ordering_seed=ordering_seed,
        training_seed=training_seed,
        ga_weights=ga_weights,
    )


def compute_and_apply_ai_move(
    moves: Sequence[object],
    *,
    algorithm: str,
    depth: int,
) -> dict[str, object]:
    """Replay moves, compute the AI's move via the real engine, apply it, and return state + metrics."""
    game, validated_moves = replay_game(moves)
    valid_algo = validate_algorithm(algorithm)
    valid_depth = validate_depth(depth)

    if game.is_terminal():
        raise InvalidGameRequestError("Oyun zaten sona ermiş; yapay zekâ hamlesi üretilemez.")

    position_id = derive_position_id(game)
    outcome = run_live_algorithm(
        game,
        algorithm=valid_algo,
        depth=valid_depth,
        run_id="live_play",
        position_id=position_id,
    )
    row_data = outcome.row
    if row_data.best_move is None:
        raise InvalidGameRequestError("Arama motoru geçerli bir hamle döndürmedi.")

    landed_row, landed_col = game.make_move(row_data.best_move)
    updated_moves = [*validated_moves, landed_col]

    return {
        "state": serialize_game_state(game, updated_moves),
        "ai_move": {
            "algorithm": row_data.algorithm,
            "depth": row_data.depth,
            "column": landed_col,
            "row": landed_row,
            "best_score": row_data.best_score,
            "visited_nodes": row_data.visited_nodes,
            "evaluated_nodes": row_data.evaluated_nodes,
            "expanded_nodes": row_data.expanded_nodes,
            "cutoffs": row_data.cutoffs,
            "elapsed_ms": round(row_data.elapsed_ms, 4),
            "ordering_seed": row_data.ordering_seed,
            "training_seed": row_data.training_seed,
        },
    }


def compare_all_algorithms(
    moves: Sequence[object],
    *,
    depth: int,
) -> dict[str, object]:
    """Run all 6 search configurations sequentially on the exact same board without mutating it.

    Verifies every configuration against Minimax via ``verify_outcome_against_minimax``
    strictly outside search timing, and guards against zero denominators when computing
    node reduction and speedup.
    """
    game, validated_moves = replay_game(moves)
    valid_depth = validate_depth(depth)

    if game.is_terminal():
        raise InvalidGameRequestError(
            "Oyun sona ermiş; bitmiş bir konumda algoritma karşılaştırması yapılamaz."
        )

    position_id = derive_position_id(game)
    outcomes: list[SingleRunOutcome] = []

    for algorithm in ALGORITHMS:
        outcome = run_live_algorithm(
            game,
            algorithm=algorithm,
            depth=valid_depth,
            run_id="live_compare",
            position_id=position_id,
        )
        outcomes.append(outcome)

    minimax_outcome = outcomes[0]
    assert minimax_outcome.row.algorithm == "minimax"
    ref_expanded = minimax_outcome.row.expanded_nodes
    ref_elapsed_ms = minimax_outcome.row.elapsed_ms

    entries: list[dict[str, object]] = []
    all_scores_match = True
    all_moves_optimal = True
    any_move_differs_with_equal_score = False

    for outcome in outcomes:
        verification = verify_outcome_against_minimax(
            game,
            outcome,
            minimax_outcome,
            raise_on_failure=False,
        )
        row = outcome.row

        if not verification.score_matches_minimax:
            all_scores_match = False
        if not (verification.move_is_legal and verification.move_is_optimal):
            all_moves_optimal = False
        if (
            verification.score_matches_minimax
            and verification.move_is_optimal
            and not verification.move_matches_minimax
        ):
            any_move_differs_with_equal_score = True

        node_reduction_pct: float | None = (
            round(100.0 * (1.0 - (row.expanded_nodes / ref_expanded)), 2)
            if ref_expanded > 0
            else None
        )
        speedup: float | None = (
            round(ref_elapsed_ms / row.elapsed_ms, 2)
            if row.elapsed_ms > 0.0 and ref_elapsed_ms > 0.0
            else None
        )

        entries.append(
            {
                "algorithm": row.algorithm,
                "best_move": row.best_move,
                "best_score": row.best_score,
                "visited_nodes": row.visited_nodes,
                "evaluated_nodes": row.evaluated_nodes,
                "expanded_nodes": row.expanded_nodes,
                "cutoffs": row.cutoffs,
                "elapsed_ms": round(row.elapsed_ms, 4),
                "ordering_seed": row.ordering_seed,
                "training_seed": row.training_seed,
                "score_matches_minimax": verification.score_matches_minimax,
                "move_matches_minimax": verification.move_matches_minimax,
                "move_is_legal": verification.move_is_legal,
                "move_is_optimal": verification.move_is_optimal,
                "verified_move_score": verification.verified_move_score,
                "node_reduction_vs_minimax_pct": node_reduction_pct,
                "speedup_vs_minimax": speedup,
            }
        )

    min_expanded = min(int(e["expanded_nodes"]) for e in entries)
    best_expanded_algos = [
        str(e["algorithm"]) for e in entries if int(e["expanded_nodes"]) == min_expanded
    ]

    min_elapsed = min(float(e["elapsed_ms"]) for e in entries)
    best_time_algos = [
        str(e["algorithm"]) for e in entries if float(e["elapsed_ms"]) == min_elapsed
    ]

    return {
        "measurement_scope": "live_single_position",
        "state": serialize_game_state(game, validated_moves),
        "depth": valid_depth,
        "minimax_score": minimax_outcome.row.best_score,
        "minimax_move": minimax_outcome.row.best_move,
        "all_scores_match_minimax": all_scores_match,
        "all_moves_optimal": all_moves_optimal,
        "any_move_differs_with_equal_score": any_move_differs_with_equal_score,
        "best_expanded_algorithms": best_expanded_algos,
        "best_time_algorithms": best_time_algos,
        "results": entries,
    }
