"""Connect Four 6x7 tahta temsili ve temel tahta mekanikleri."""

from __future__ import annotations

from .constants import COLS, CONNECT_N, EMPTY, PLAYER_1, PLAYER_2, ROWS
from .exceptions import ColumnFullError, InvalidColumnError, InvalidCoordinateError

# Kazanma kontrolü için dört yön ekseni: yatay, dikey, pozitif çapraz ve negatif çapraz
_WIN_AXES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 0),
    (-1, 1),
    (1, 1),
)


class Board:
    """6x7 2D liste tabanlı Connect Four oyun tahtası."""

    def __init__(self) -> None:
        self._grid: list[list[int]] = []
        self._col_heights: list[int] = []
        self.reset()

    def reset(self) -> None:
        """Tahtayı ve sütun yüksekliklerini sıfırlar."""
        self._grid = [[EMPTY] * COLS for _ in range(ROWS)]
        self._col_heights = [0] * COLS

    @staticmethod
    def _is_strict_int(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    def _validate_col(self, col: object) -> int:
        if not self._is_strict_int(col) or not (0 <= col < COLS):
            raise InvalidColumnError(f"Geçersiz sütun: {col!r}. Sütun 0 ile {COLS - 1} arasında tam sayı olmalıdır.")
        return col

    def _validate_coords(self, row: object, col: object) -> tuple[int, int]:
        if (
            not self._is_strict_int(row)
            or not self._is_strict_int(col)
            or not (0 <= row < ROWS)
            or not (0 <= col < COLS)
        ):
            raise InvalidCoordinateError(f"Geçersiz koordinat: ({row!r}, {col!r}).")
        return row, col

    def is_valid_column(self, col: object) -> bool:
        """Sütunun geçerli bir tam sayı ve sınırlar içinde olup olmadığını döndürür."""
        return self._is_strict_int(col) and 0 <= col < COLS

    def is_column_full(self, col: int) -> bool:
        """Belirtilen sütunun dolu olup olmadığını döndürür."""
        valid_col = self._validate_col(col)
        return self._col_heights[valid_col] >= ROWS

    def get_column_height(self, col: int) -> int:
        """Belirtilen sütundaki taş sayısını döndürür."""
        valid_col = self._validate_col(col)
        return self._col_heights[valid_col]

    def get_available_columns(self) -> list[int]:
        """Dolu olmayan sütun indekslerini 0..6 sırasında döndürür."""
        return [col for col in range(COLS) if self._col_heights[col] < ROWS]

    def get_cell(self, row: int, col: int) -> int:
        """Verilen (row, col) hücresinin değerini döndürür."""
        valid_row, valid_col = self._validate_coords(row, col)
        return self._grid[valid_row][valid_col]

    def drop_disc(self, col: int, player: int) -> int:
        """Yerçekimi kuralıyla sütuna taş bırakır ve yerleşilen satırı döndürür."""
        valid_col = self._validate_col(col)
        if not self._is_strict_int(player) or player not in (PLAYER_1, PLAYER_2):
            raise ValueError(f"Geçersiz oyuncu değeri: {player!r}.")
        if self._col_heights[valid_col] >= ROWS:
            raise ColumnFullError(f"Sütun {valid_col} dolu.")

        # Yerçekimi kuralı: en alttaki boş satır (ROWS - 1) üzerinden yukarı doğru yerleşim
        row = ROWS - 1 - self._col_heights[valid_col]
        self._grid[row][valid_col] = player
        self._col_heights[valid_col] += 1
        return row

    def remove_top_disc(self, col: int) -> int:
        """Belirtilen sütundaki son (en üstteki) taşı kaldırır ve satırını döndürür."""
        valid_col = self._validate_col(col)
        if self._col_heights[valid_col] == 0:
            raise ValueError(f"Sütun {valid_col} boş; kaldırılacak taş yok.")

        row = ROWS - self._col_heights[valid_col]
        self._grid[row][valid_col] = EMPTY
        self._col_heights[valid_col] -= 1
        return row

    def _count_direction(self, row: int, col: int, d_row: int, d_col: int, player: int) -> int:
        count = 0
        r = row + d_row
        c = col + d_col
        while 0 <= r < ROWS and 0 <= c < COLS and self._grid[r][c] == player:
            count += 1
            r += d_row
            c += d_col
        return count

    def check_win_at(self, row: int, col: int) -> bool:
        """Verilen hücre çevresinde dört yönde yerel kazanma kontrolü yapar."""
        valid_row, valid_col = self._validate_coords(row, col)
        player = self._grid[valid_row][valid_col]
        if player == EMPTY:
            return False

        for d_row, d_col in _WIN_AXES:
            total = (
                1
                + self._count_direction(valid_row, valid_col, d_row, d_col, player)
                + self._count_direction(valid_row, valid_col, -d_row, -d_col, player)
            )
            if total >= CONNECT_N:
                return True
        return False

    def get_grid_copy(self) -> list[list[int]]:
        """Tahta ızgarasının bağımsız bir kopyasını döndürür."""
        return [row[:] for row in self._grid]

    def clone(self) -> Board:
        """Board nesnesinin bağımsız bir derin kopyasını döndürür."""
        cloned = Board.__new__(Board)
        cloned._grid = [row[:] for row in self._grid]
        cloned._col_heights = self._col_heights[:]
        return cloned
