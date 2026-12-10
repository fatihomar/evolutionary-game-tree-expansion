"""Connect Four oyun sabitleri ve durum tanımları."""

from enum import Enum
from typing import Final

ROWS: Final[int] = 6
COLS: Final[int] = 7
CONNECT_N: Final[int] = 4

EMPTY: Final[int] = 0
PLAYER_1: Final[int] = 1
PLAYER_2: Final[int] = 2


class GameStatus(Enum):
    """Oyunun güncel durumunu temsil eder."""

    IN_PROGRESS = "IN_PROGRESS"
    WIN_PLAYER_1 = "WIN_PLAYER_1"
    WIN_PLAYER_2 = "WIN_PLAYER_2"
    DRAW = "DRAW"
