"""Move Ordering modülü ve Alpha-Beta entegrasyonu birim testleri."""

import ast
import math
from pathlib import Path

import pytest

import src.search as search_pkg
from src.game import COLS, CONNECT_N, PLAYER_1, PLAYER_2, ROWS, ConnectFourGame
from src.search import (
    DEFAULT_WEIGHTS,
    VECTOR_LENGTH,
    MoveOrderingWeights,
    alphabeta_search,
    center_first_orderer,
    create_weighted_orderer,
    extract_move_features,
    minimax_search,
    order_moves,
    score_move,
)
from src.search.move_ordering import _CELL_WINDOWS


def _build_game(starting_player: int, moves: tuple[int, ...]) -> ConnectFourGame:
    game = ConnectFourGame(starting_player=starting_player)
    for col in moves:
        assert not game.is_terminal()
        game.make_move(col)
    return game


def test_local_windows_max_is_13_at_center_cells() -> None:
    counts = [[len(_CELL_WINDOWS[r][c]) for c in range(COLS)] for r in range(ROWS)]
    max_count = max(count for row in counts for count in row)
    assert max_count == 13

    max_cells = [(r, c) for r in range(ROWS) for c in range(COLS) if counts[r][c] == 13]
    assert max_cells == [(2, 3), (3, 3)]

    for r, c in max_cells:
        horiz = vert = pos_diag = neg_diag = 0
        for window in _CELL_WINDOWS[r][c]:
            assert len(window) == CONNECT_N
            assert (r, c) in window
            dr = window[1][0] - window[0][0]
            dc = window[1][1] - window[0][1]
            if dr == 0 and dc == 1:
                horiz += 1
            elif dr == 1 and dc == 0:
                vert += 1
            elif dr == -1 and dc == 1:
                pos_diag += 1
            elif dr == 1 and dc == 1:
                neg_diag += 1
        assert (horiz, vert, pos_diag, neg_diag) == (4, 3, 3, 3)


def test_center_proximity_feature_across_all_columns() -> None:
    game = ConnectFourGame()
    expected = [0, 1, 2, 3, 2, 1, 0]
    for col, exp_prox in enumerate(expected):
        features = extract_move_features(game, col)
        assert features == (0, 0, exp_prox, 0, 0, 0, 0)


@pytest.mark.parametrize("starting_player", [PLAYER_1, PLAYER_2])
def test_immediate_win_and_immediate_block_features_both_players(starting_player: int) -> None:
    # Aktif oyuncunun (5,0), (5,1), (5,2) taşları var -> sütun 3 anlık kazanma
    win_game = _build_game(starting_player, (0, 6, 1, 6, 2, 5))
    f_win = extract_move_features(win_game, 3)
    assert f_win[0] == 1  # anlık kazanma (immediate_win)
    assert f_win[1] == 0  # anlık engelleme (immediate_block)

    # Rakibin (5,0), (5,1), (5,2) taşları var -> sıradaki oyuncu için sütun 3 anlık engelleme
    block_game = _build_game(starting_player, (0, 6, 1, 6, 2))
    f_block = extract_move_features(block_game, 3)
    assert f_block[0] == 0
    assert f_block[1] == 1  # anlık engelleme (immediate_block)


def test_created_and_blocked_features_are_strictly_local_to_candidate_cell() -> None:
    # P1: (5,0) ve (5,1); P2: (5,5) ve (5,6)
    # Sütun 2 -> P1 için (5,0)-(5,1)-(5,2)-(5,3) penceresinde 1 adet open_three_created
    # Sütun 4 -> P2'nin (5,3)-(5,4)-(5,5)-(5,6) 2'li tehdidini keser -> 1 adet opponent_two_blocked
    game = _build_game(PLAYER_1, (0, 5, 1, 6))

    f_col2 = extract_move_features(game, 2)
    assert f_col2[3] == 1  # open_three_created (sadece (5,2) üzerinden yeni oluşan)
    assert f_col2[5] == 0  # opponent_two_blocked (uzaktaki P2 2'lisi sayılmamalı)

    # Sütun 0 üstüne oynamak (4,0): dikeyde (5,0)-(4,0)-(3,0)-(2,0) 2'li oluşturur,
    # yataydaki mevcut (5,0)-(5,1) P1 taşlarını tekrar saymaz!
    f_col0 = extract_move_features(game, 0)
    assert f_col0[3] == 0
    assert f_col0[4] >= 1  # open_two_created (dikey/çapraz yeni 2'li)

    f_col4 = extract_move_features(game, 4)
    assert f_col4[3] == 0  # uzaktaki (5,0)-(5,1) P1 hattı burada sayılmamalı
    assert f_col4[5] == 1  # opponent_two_blocked: (5,3..6) penceresinde P2'nin 2'lisini engeller


def test_gives_opponent_win_above_feature_and_top_row_boundary() -> None:
    # P2'nin 4. satırda (4,0), (4,1), (4,2) taşları hazır; (5,2)=P2 olduğu için P1'in (5,3)'te anlık kazanması yok.
    # P1 sütun 3'e (5,3) oynarsa P2 hemen (4,3) oynayarak yatay kazanabilir!
    game = _build_game(PLAYER_1, (0, 0, 1, 1, 6, 2, 6, 2))
    assert game.get_current_player() == PLAYER_1
    assert game.get_cell(4, 0) == PLAYER_2
    assert game.get_cell(4, 1) == PLAYER_2
    assert game.get_cell(4, 2) == PLAYER_2

    f_gift = extract_move_features(game, 3)
    assert f_gift[0] == 0  # immediate_win yok
    assert f_gift[6] == 1  # rakibe üstten kazanma fırsatı (gives_opponent_win_above)
    assert score_move(game, 3, DEFAULT_WEIGHTS) < score_move(game, 4, DEFAULT_WEIGHTS)

    # Üst satır (row == 0) sınır testi: sütun 0'da 5 taş varken 6. taş row=0'a iner -> üst hücre yok (0)
    top_game = _build_game(PLAYER_1, (0, 0, 0, 0, 0))
    f_top = extract_move_features(top_game, 0)
    assert f_top[6] == 0


def test_center_first_orderer_and_no_in_place_mutation() -> None:
    game = ConnectFourGame()
    original = [0, 1, 2, 3, 4, 5, 6]
    ordered = center_first_orderer(game, original)

    assert ordered == [3, 2, 4, 1, 5, 0, 6]
    assert original == [0, 1, 2, 3, 4, 5, 6]
    assert ordered is not original

    subset = [0, 2, 4, 6]
    assert center_first_orderer(game, subset) == [2, 4, 0, 6]
    assert subset == [0, 2, 4, 6]


def test_stable_sorting_preserves_original_order_on_ties() -> None:
    game = _build_game(PLAYER_1, (3, 2, 4, 1))
    zero_weights = MoveOrderingWeights.from_vector([0, 0, 0, 0, 0, 0, 0])
    custom_order = [5, 0, 6, 2, 4, 1, 3]

    ordered = order_moves(game, custom_order, zero_weights)
    assert ordered == custom_order
    assert ordered is not custom_order


def test_weighted_ordering_prioritizes_win_block_and_penalizes_gift() -> None:
    # Anlık kazanma 1. sırada olmalı
    win_game = _build_game(PLAYER_1, (0, 6, 1, 6, 2, 5))
    ordered_win = order_moves(win_game, win_game.get_legal_moves(), DEFAULT_WEIGHTS)
    assert ordered_win[0] == 3

    # Anlık rakip engelleme 1. sırada olmalı
    block_game = _build_game(PLAYER_1, (0, 6, 1, 6, 2))
    ordered_block = order_moves(block_game, block_game.get_legal_moves(), DEFAULT_WEIGHTS)
    assert ordered_block[0] == 3

    # Rakibe üstten kazanma veren sütun 3 en sona itilmeli
    gift_game = _build_game(PLAYER_1, (0, 0, 1, 1, 6, 2, 6, 2))
    ordered_gift = order_moves(gift_game, gift_game.get_legal_moves(), DEFAULT_WEIGHTS)
    assert ordered_gift[-1] == 3


def test_weights_from_vector_validation_and_roundtrip() -> None:
    assert VECTOR_LENGTH == 7
    vec = [100, 50.5, 3, 20, 5, 10, -200.25]
    weights = MoveOrderingWeights.from_vector(vec)
    assert weights.to_vector() == (100.0, 50.5, 3.0, 20.0, 5.0, 10.0, -200.25)
    assert all(isinstance(v, float) for v in weights.to_vector())

    invalid_vectors: list[object] = [
        [],
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 6, 7, 8],
        "1234567",
        None,
        123,
        [True, 1, 2, 3, 4, 5, 6],
        [1, False, 2, 3, 4, 5, 6],
        [1, 2, math.nan, 4, 5, 6, 7],
        [1, 2, math.inf, 4, 5, 6, 7],
        [1, 2, -math.inf, 4, 5, 6, 7],
        [1, 2, "3", 4, 5, 6, 7],
        [1, 2, None, 4, 5, 6, 7],
    ]
    for bad in invalid_vectors:
        with pytest.raises(ValueError):
            MoveOrderingWeights.from_vector(bad)  # type: ignore[arg-type]


def test_order_moves_calls_get_board_copy_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _build_game(PLAYER_1, (3, 2, 4, 1))
    call_count = 0
    original_get_board_copy = game.get_board_copy

    def counted_get_board_copy() -> list[list[int]]:
        nonlocal call_count
        call_count += 1
        return original_get_board_copy()

    monkeypatch.setattr(game, "get_board_copy", counted_get_board_copy)
    legal_moves = game.get_legal_moves()
    ordered = order_moves(game, legal_moves, DEFAULT_WEIGHTS)

    assert call_count == 1
    assert set(ordered) == set(legal_moves)
    assert len(ordered) == len(legal_moves)

    # Boş veya tek elemanlı listede kopya alınmadan güvenli dönüş
    call_count = 0
    assert order_moves(game, [], DEFAULT_WEIGHTS) == []
    assert order_moves(game, [3], DEFAULT_WEIGHTS) == [3]
    assert call_count == 0


@pytest.mark.parametrize(
    "bad_orderer",
    [
        lambda g, m: m[:-1],                    # eksik hamle
        lambda g, m: m + [m[0]],                # fazla uzunluk / tekrar
        lambda g, m: [m[0]] * len(m),           # tekrarlanan hamle (aynı uzunluk)
        lambda g, m: [99] + m[1:],              # yasa dışı sütun
        lambda g, m: [True] + m[1:],            # bool eleman
        lambda g, m: tuple(m),                  # list dışı dönüş türü
    ],
)
def test_alphabeta_rejects_invalid_move_orderer_outputs(bad_orderer: object) -> None:
    game = _build_game(PLAYER_1, (3, 2, 4, 1))
    before_board = game.get_board_copy()
    before_count = game.get_move_count()

    with pytest.raises(ValueError):
        alphabeta_search(game, depth=2, move_orderer=bad_orderer)  # type: ignore[arg-type]

    assert game.get_board_copy() == before_board
    assert game.get_move_count() == before_count


def test_alphabeta_protects_legal_moves_mutation_and_restores_state_on_orderer_error() -> None:
    game = _build_game(PLAYER_1, (3, 3, 2, 4))
    before_board = game.get_board_copy()
    before_player = game.get_current_player()
    before_count = game.get_move_count()
    before_last = game.get_last_move()

    # Girdi listesini yerinde bozan ancak geçerli permütasyon döndüren orderer
    def mutating_orderer(_game: ConnectFourGame, moves: list[int]) -> list[int]:
        res = list(reversed(moves))
        moves.clear()
        return res

    res_mut = alphabeta_search(game, depth=2, move_orderer=mutating_orderer)
    res_raw = alphabeta_search(game, depth=2)
    assert res_mut.best_score == res_raw.best_score
    assert game.get_board_copy() == before_board

    # Derinlikte (iç düğümde) hata fırlatan orderer -> try/finally ile tam geri yükleme
    calls = 0

    def failing_orderer(_game: ConnectFourGame, moves: list[int]) -> list[int]:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise RuntimeError("İç düğümde simüle edilmiş orderer hatası")
        return list(moves)

    with pytest.raises(RuntimeError, match="İç düğümde simüle edilmiş orderer hatası"):
        alphabeta_search(game, depth=3, move_orderer=failing_orderer)

    assert game.get_board_copy() == before_board
    assert game.get_current_player() == before_player
    assert game.get_move_count() == before_count
    assert game.get_last_move() == before_last


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize(
    ("starting_player", "moves"),
    [
        (PLAYER_1, ()),
        (PLAYER_1, (3,)),
        (PLAYER_1, (3, 3, 2, 4)),
        (PLAYER_1, (3, 3, 2, 4, 2, 5)),
        (PLAYER_1, (0, 6, 1, 6, 2, 5)),
        (PLAYER_2, (0, 6, 1, 6, 2, 5)),
        (PLAYER_1, (0, 6, 1, 6, 2)),
        (PLAYER_1, (1, 6, 2, 6, 3)),
    ],
)
def test_search_equivalence_with_center_first_and_weighted_orderers(
    starting_player: int,
    moves: tuple[int, ...],
    depth: int,
) -> None:
    base = _build_game(starting_player, moves)
    weighted_orderer = create_weighted_orderer(DEFAULT_WEIGHTS)

    mm = minimax_search(base.clone(), depth=depth)
    ab_raw = alphabeta_search(base.clone(), depth=depth)
    ab_center = alphabeta_search(base.clone(), depth=depth, move_orderer=center_first_orderer)
    ab_weighted = alphabeta_search(base.clone(), depth=depth, move_orderer=weighted_orderer)

    assert ab_raw.best_score == mm.best_score
    assert ab_center.best_score == mm.best_score
    assert ab_weighted.best_score == mm.best_score

    assert ab_center.stats.visited_nodes <= mm.stats.visited_nodes
    assert ab_weighted.stats.visited_nodes <= mm.stats.visited_nodes

    if depth == 1:
        assert ab_center.stats.cutoffs == 0
        assert ab_weighted.stats.cutoffs == 0
        assert ab_center.stats.visited_nodes == mm.stats.visited_nodes
        assert ab_weighted.stats.visited_nodes == mm.stats.visited_nodes


def test_depth_4_equivalence_and_state_preservation() -> None:
    base = _build_game(PLAYER_1, (3, 3, 2, 4, 2, 5))
    before_board = base.get_board_copy()
    weighted_orderer = create_weighted_orderer(DEFAULT_WEIGHTS)

    mm = minimax_search(base.clone(), depth=4)
    ab_raw = alphabeta_search(base.clone(), depth=4)
    ab_center = alphabeta_search(base, depth=4, move_orderer=center_first_orderer)
    ab_weighted = alphabeta_search(base, depth=4, move_orderer=weighted_orderer)

    assert ab_center.best_score == ab_weighted.best_score == ab_raw.best_score == mm.best_score
    assert ab_center.stats.visited_nodes < mm.stats.visited_nodes
    assert ab_weighted.stats.visited_nodes < mm.stats.visited_nodes
    assert ab_center.stats.cutoffs > 0
    assert ab_weighted.stats.cutoffs > 0
    assert base.get_board_copy() == before_board


def test_public_exports_include_stage7_and_preserve_previous() -> None:
    required = {
        "WIN_SCORE",
        "SearchStats",
        "SearchResult",
        "evaluate_board",
        "evaluate_terminal",
        "minimax_search",
        "alphabeta_search",
        "MoveOrderer",
        "MoveOrderingWeights",
        "VECTOR_LENGTH",
        "DEFAULT_WEIGHTS",
        "center_first_orderer",
        "extract_move_features",
        "score_move",
        "order_moves",
        "create_weighted_orderer",
    }
    assert required.issubset(set(search_pkg.__all__))


def test_move_ordering_module_ast_isolation() -> None:
    forbidden = {"numpy", "pandas", "matplotlib", "pytest", "ga", "experiments", "ui"}
    source = Path("src/search/move_ordering.py").read_text(encoding="utf-8")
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
