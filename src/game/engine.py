"""Connect Four oyun kuralları ve ekip geneli API sözleşmesi."""

from __future__ import annotations

from .board import Board
from .constants import COLS, EMPTY, PLAYER_1, PLAYER_2, ROWS, GameStatus
from .exceptions import EmptyHistoryError, GameOverError

# 4'lü dizilim en erken 7. hamlede (1. oyuncunun 4. taşında) oluşabilir
_MAX_MOVES: int = ROWS * COLS
_MIN_MOVES_FOR_WIN: int = 7


class ConnectFourGame:
    """Connect Four oyun motorunun birleşik genel arayüzü."""

    def __init__(self, starting_player: int = PLAYER_1) -> None:
        self._board: Board = Board()
        self._current_player: int = PLAYER_1
        self._move_history: list[tuple[int, int, int]] = []
        self._status: GameStatus = GameStatus.IN_PROGRESS
        self._winner: int = EMPTY
        self.reset(starting_player)

    @staticmethod
    def _validate_player(player: object) -> int:
        if isinstance(player, bool) or not isinstance(player, int) or player not in (PLAYER_1, PLAYER_2):
            raise ValueError(f"Geçersiz başlangıç oyuncusu: {player!r}.")
        return player

    def reset(self, starting_player: int = PLAYER_1) -> None:
        """Oyun durumunu ve tahtayı temiz şekilde sıfırlar."""
        valid_player = self._validate_player(starting_player)
        self._board.reset()
        self._current_player = valid_player
        self._move_history = []
        self._status = GameStatus.IN_PROGRESS
        self._winner = EMPTY

    def get_legal_moves(self) -> list[int]:
        """Oynanabilir sütunları 0..6 sırasında döndürür; oyun bittiyse boş liste döner."""
        if self.is_terminal():
            return []
        return self._board.get_available_columns()

    def is_valid_move(self, col: object) -> bool:
        """İstisna fırlatmadan hamlenin geçerli olup olmadığını döndürür."""
        if self.is_terminal():
            return False
        if not self._board.is_valid_column(col):
            return False
        return not self._board.is_column_full(col)

    def make_move(self, col: int) -> tuple[int, int]:
        """Geçerli hamleyi uygular, oyun durumunu günceller ve (row, col) döndürür."""
        if self.is_terminal():
            raise GameOverError("Oyun sona erdi; yeni hamle yapılamaz.")

        player = self._current_player
        row = self._board.drop_disc(col, player)
        self._move_history.append((row, col, player))
        move_count = len(self._move_history)

        # En az 7 hamle oynanmadan kazanma mümkün olmadığından gereksiz kontrol atlanır
        if move_count >= _MIN_MOVES_FOR_WIN and self._board.check_win_at(row, col):
            self._winner = player
            self._status = GameStatus.WIN_PLAYER_1 if player == PLAYER_1 else GameStatus.WIN_PLAYER_2
        elif move_count == _MAX_MOVES:
            self._status = GameStatus.DRAW
        else:
            self._current_player = PLAYER_2 if player == PLAYER_1 else PLAYER_1

        return row, col

    def undo_move(self) -> tuple[int, int]:
        """Son hamleyi geri alır, tüm oyun durumunu eksiksiz geri yükler ve (row, col) döndürür."""
        if not self._move_history:
            raise EmptyHistoryError("Geri alınacak hamle bulunmuyor.")

        row, col, player = self._move_history.pop()
        self._board.remove_top_disc(col)
        self._current_player = player
        self._status = GameStatus.IN_PROGRESS
        self._winner = EMPTY
        return row, col

    def clone(self) -> ConnectFourGame:
        """Oyun durumunun tamamen bağımsız bir derin kopyasını döndürür."""
        cloned = ConnectFourGame.__new__(ConnectFourGame)
        cloned._board = self._board.clone()
        cloned._current_player = self._current_player
        cloned._move_history = self._move_history.copy()
        cloned._status = self._status
        cloned._winner = self._winner
        return cloned

    def get_cell(self, row: int, col: int) -> int:
        """Belirtilen (row, col) hücresinin değerini döndürür."""
        return self._board.get_cell(row, col)

    def get_board_copy(self) -> list[list[int]]:
        """6x7 tahtanın bağımsız bir kopyasını döndürür."""
        return self._board.get_grid_copy()

    def get_current_player(self) -> int:
        """Sıradaki aktif oyuncuyu döndürür."""
        return self._current_player

    def get_status(self) -> GameStatus:
        """Güncel oyun durumunu döndürür."""
        return self._status

    def get_winner(self) -> int:
        """Kazanan oyuncuyu veya kazanan yoksa EMPTY döndürür."""
        return self._winner

    def is_terminal(self) -> bool:
        """Oyunun bitip bitmediğini döndürür."""
        return self._status is not GameStatus.IN_PROGRESS

    def is_draw(self) -> bool:
        """Oyunun beraberlikle bitip bitmediğini döndürür."""
        return self._status is GameStatus.DRAW

    def get_move_count(self) -> int:
        """Oynanan toplam hamle sayısını döndürür."""
        return len(self._move_history)

    def get_last_move(self) -> tuple[int, int] | None:
        """Son hamlenin (row, col) koordinatını veya hamle yoksa None döndürür."""
        if not self._move_history:
            return None
        row, col, _ = self._move_history[-1]
        return row, col
