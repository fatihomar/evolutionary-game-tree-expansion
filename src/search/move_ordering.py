"""Connect Four Alpha-Beta Pruning için hamle sıralama (Move Ordering) modülü."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from src.game import (
    COLS,
    CONNECT_N,
    EMPTY,
    PLAYER_1,
    PLAYER_2,
    ROWS,
    ColumnFullError,
    ConnectFourGame,
    InvalidColumnError,
)

MoveOrderer = Callable[[ConnectFourGame, list[int]], list[int]]

VECTOR_LENGTH: Final[int] = 7
CENTER_COL: Final[int] = COLS // 2

_Window = tuple[tuple[int, int], ...]
_SiblingWindow = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


def _build_all_windows() -> tuple[_Window, ...]:
    """6x7 tahtadaki 69 adet 4 hücrelik pencereyi üretir."""
    windows: list[_Window] = []

    for r in range(ROWS):
        for c in range(COLS - CONNECT_N + 1):
            windows.append(tuple((r, c + i) for i in range(CONNECT_N)))

    for r in range(ROWS - CONNECT_N + 1):
        for c in range(COLS):
            windows.append(tuple((r + i, c) for i in range(CONNECT_N)))

    for r in range(CONNECT_N - 1, ROWS):
        for c in range(COLS - CONNECT_N + 1):
            windows.append(tuple((r - i, c + i) for i in range(CONNECT_N)))

    for r in range(ROWS - CONNECT_N + 1):
        for c in range(COLS - CONNECT_N + 1):
            windows.append(tuple((r + i, c + i) for i in range(CONNECT_N)))

    return tuple(windows)


def _build_cell_window_tables() -> tuple[
    tuple[tuple[tuple[_Window, ...], ...], ...],
    tuple[tuple[tuple[_SiblingWindow, ...], ...], ...],
]:
    """Her (row, col) hücresinden geçen yerel 4'lü pencereleri önceden hesaplar (maks. 13)."""
    all_windows = _build_all_windows()
    full_grid: list[list[list[_Window]]] = [[[] for _ in range(COLS)] for _ in range(ROWS)]
    sibling_grid: list[list[list[_SiblingWindow]]] = [[[] for _ in range(COLS)] for _ in range(ROWS)]

    for window in all_windows:
        for cell in window:
            r, c = cell
            full_grid[r][c].append(window)
            others = tuple(pos for pos in window if pos != cell)
            sibling_grid[r][c].append(others)  # type: ignore[arg-type]

    full_table = tuple(tuple(tuple(full_grid[r][c]) for c in range(COLS)) for r in range(ROWS))
    sibling_table = tuple(tuple(tuple(sibling_grid[r][c]) for c in range(COLS)) for r in range(ROWS))
    return full_table, sibling_table


_CELL_WINDOWS, _CELL_SIBLING_WINDOWS = _build_cell_window_tables()


@dataclass(frozen=True)
class MoveOrderingWeights:
    """7 özellikli sabit sıralı hamle sıralama ağırlık vektörü."""

    w_win: float
    w_block: float
    w_center: float
    w_three: float
    w_two: float
    w_opp_two: float
    w_gift_penalty: float

    def to_vector(self) -> tuple[float, ...]:
        """Ağırlıkları sabit 7'li sırada tuple olarak döndürür."""
        return (
            self.w_win,
            self.w_block,
            self.w_center,
            self.w_three,
            self.w_two,
            self.w_opp_two,
            self.w_gift_penalty,
        )

    @classmethod
    def from_vector(cls, values: Sequence[float]) -> MoveOrderingWeights:
        """7 elemanlı sayısal vektörü doğrulayarak MoveOrderingWeights oluşturur."""
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise ValueError("Ağırlık vektörü 7 elemanlı bir sayı dizisi olmalıdır.")
        if len(values) != VECTOR_LENGTH:
            raise ValueError(f"Ağırlık vektörü tam olarak {VECTOR_LENGTH} eleman içermelidir; alınan: {len(values)}.")

        parsed: list[float] = []
        for idx, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"İndeks {idx} geçersiz ağırlık türü: {value!r}.")
            float_val = float(value)
            if not math.isfinite(float_val):
                raise ValueError(f"İndeks {idx} sonlu bir sayı olmalıdır (NaN/Inf yasak): {value!r}.")
            parsed.append(float_val)

        return cls(*parsed)


DEFAULT_WEIGHTS: Final[MoveOrderingWeights] = MoveOrderingWeights(
    w_win=10_000.0,
    w_block=5_000.0,
    w_center=10.0,
    w_three=80.0,
    w_two=15.0,
    w_opp_two=25.0,
    w_gift_penalty=-500.0,
)


def _find_landing_row(grid: list[list[int]], col: int) -> int:
    if isinstance(col, bool) or not isinstance(col, int) or not (0 <= col < COLS):
        raise InvalidColumnError(f"Geçersiz sütun: {col!r}.")
    for r in range(ROWS - 1, -1, -1):
        if grid[r][col] == EMPTY:
            return r
    raise ColumnFullError(f"Sütun {col} dolu.")


def _extract_move_features_from_grid(
    grid: list[list[int]],
    col: int,
    active_player: int,
) -> tuple[int, int, int, int, int, int, int]:
    """Paylaşılan tahta kopyası üzerinden aday hamle için 7 yerel özelliği çıkarır."""
    row = _find_landing_row(grid, col)
    opponent = PLAYER_2 if active_player == PLAYER_1 else PLAYER_1

    immediate_win = 0
    immediate_block = 0
    center_proximity = CENTER_COL - abs(col - CENTER_COL)
    open_three_created = 0
    open_two_created = 0
    opponent_two_blocked = 0
    gives_opponent_win_above = 0

    for (r1, c1), (r2, c2), (r3, c3) in _CELL_SIBLING_WINDOWS[row][col]:
        v1 = grid[r1][c1]
        v2 = grid[r2][c2]
        v3 = grid[r3][c3]

        active_cnt = (v1 == active_player) + (v2 == active_player) + (v3 == active_player)
        opp_cnt = (v1 == opponent) + (v2 == opponent) + (v3 == opponent)
        empty_cnt = (v1 == EMPTY) + (v2 == EMPTY) + (v3 == EMPTY)

        if active_cnt == 3:
            immediate_win = 1
        elif active_cnt == 2 and empty_cnt == 1:
            open_three_created += 1
        elif active_cnt == 1 and empty_cnt == 2:
            open_two_created += 1
        elif opp_cnt == 3:
            immediate_block = 1
        elif opp_cnt == 2 and empty_cnt == 1:
            opponent_two_blocked += 1

    # Bu hamle yapıldığında hemen üstteki hücre rakibe anında 4'lü kazanma fırsatı veriyorsa işaretle
    if row > 0:
        above_row = row - 1
        for (r1, c1), (r2, c2), (r3, c3) in _CELL_SIBLING_WINDOWS[above_row][col]:
            if grid[r1][c1] == opponent and grid[r2][c2] == opponent and grid[r3][c3] == opponent:
                gives_opponent_win_above = 1
                break

    return (
        immediate_win,
        immediate_block,
        center_proximity,
        open_three_created,
        open_two_created,
        opponent_two_blocked,
        gives_opponent_win_above,
    )


def _score_move_from_grid(
    grid: list[list[int]],
    col: int,
    active_player: int,
    weights: MoveOrderingWeights,
) -> float:
    """Paylaşılan tahta kopyası üzerinden aday hamlenin doğrusal sıralama puanını hesaplar."""
    f0, f1, f2, f3, f4, f5, f6 = _extract_move_features_from_grid(grid, col, active_player)
    return (
        weights.w_win * f0
        + weights.w_block * f1
        + weights.w_center * f2
        + weights.w_three * f3
        + weights.w_two * f4
        + weights.w_opp_two * f5
        + weights.w_gift_penalty * f6
    )


def center_first_orderer(game: ConnectFourGame, legal_moves: list[int]) -> list[int]:
    """Geçerli hamleleri merkeze yakınlığa göre kararlı (stable) biçimde sıralar."""
    _ = game
    return sorted(legal_moves, key=lambda col: abs(col - CENTER_COL))


def extract_move_features(
    game: ConnectFourGame,
    col: int,
) -> tuple[int, int, int, int, int, int, int]:
    """Aktif oyuncu perspektifinden tek bir aday hamlenin 7 özelliğini döndürür."""
    grid = game.get_board_copy()
    return _extract_move_features_from_grid(grid, col, game.get_current_player())


def score_move(
    game: ConnectFourGame,
    col: int,
    weights: MoveOrderingWeights = DEFAULT_WEIGHTS,
) -> float:
    """Aktif oyuncu perspektifinden tek bir aday hamlenin sıralama puanını döndürür."""
    grid = game.get_board_copy()
    return _score_move_from_grid(grid, col, game.get_current_player(), weights)


def order_moves(
    game: ConnectFourGame,
    legal_moves: list[int],
    weights: MoveOrderingWeights = DEFAULT_WEIGHTS,
) -> list[int]:
    """Tek bir tahta kopyası kullanarak geçerli hamleleri ağırlıklı puana göre kararlı sıralar."""
    if len(legal_moves) <= 1:
        return list(legal_moves)

    grid = game.get_board_copy()
    active_player = game.get_current_player()
    scores = {col: _score_move_from_grid(grid, col, active_player, weights) for col in legal_moves}
    return sorted(legal_moves, key=lambda col: scores[col], reverse=True)


def create_weighted_orderer(weights: MoveOrderingWeights = DEFAULT_WEIGHTS) -> MoveOrderer:
    """Verilen ağırlık vektörüne bağlı MoveOrderer fonksiyonu oluşturur."""

    def _orderer(game: ConnectFourGame, legal_moves: list[int]) -> list[int]:
        return order_moves(game, legal_moves, weights)

    return _orderer
