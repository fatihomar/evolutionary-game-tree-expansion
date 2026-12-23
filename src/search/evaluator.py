"""Connect Four için statik sezgisel ve terminal değerlendirme fonksiyonları."""

from typing import Final

from src.game import COLS, CONNECT_N, EMPTY, PLAYER_1, PLAYER_2, ROWS, ConnectFourGame

WIN_SCORE: Final[int] = 1_000_000

CENTER_COL: Final[int] = COLS // 2
CENTER_WEIGHT: Final[int] = 3
TWO_WEIGHT: Final[int] = 2
THREE_WEIGHT: Final[int] = 10
OPP_TWO_WEIGHT: Final[int] = 2
OPP_THREE_WEIGHT: Final[int] = 12
FOUR_WEIGHT: Final[int] = 1_000


def _build_windows() -> tuple[tuple[tuple[int, int], ...], ...]:
    """6x7 tahta üzerindeki 69 adet 4 hücrelik pencere koordinatını önceden üretir."""
    windows: list[tuple[tuple[int, int], ...]] = []

    # Yatay pencereler (24)
    for r in range(ROWS):
        for c in range(COLS - CONNECT_N + 1):
            windows.append(tuple((r, c + i) for i in range(CONNECT_N)))

    # Dikey pencereler (21)
    for r in range(ROWS - CONNECT_N + 1):
        for c in range(COLS):
            windows.append(tuple((r + i, c) for i in range(CONNECT_N)))

    # Pozitif çapraz pencereler / (12)
    for r in range(CONNECT_N - 1, ROWS):
        for c in range(COLS - CONNECT_N + 1):
            windows.append(tuple((r - i, c + i) for i in range(CONNECT_N)))

    # Negatif çapraz pencereler \ (12)
    for r in range(ROWS - CONNECT_N + 1):
        for c in range(COLS - CONNECT_N + 1):
            windows.append(tuple((r + i, c + i) for i in range(CONNECT_N)))

    return tuple(windows)


WINDOWS: Final[tuple[tuple[tuple[int, int], ...], ...]] = _build_windows()


def _validate_player(player: object) -> int:
    if isinstance(player, bool) or not isinstance(player, int) or player not in (PLAYER_1, PLAYER_2):
        raise ValueError(f"Geçersiz oyuncu değeri: {player!r}.")
    return player


def evaluate_terminal(game: ConnectFourGame, root_player: int, depth: int) -> int:
    """Bitiş durumundaki oyunu kök oyuncu perspektifinden derinlik ayarlı puanlar."""
    valid_player = _validate_player(root_player)
    if not game.is_terminal():
        raise ValueError("evaluate_terminal yalnızca bitmiş oyun durumlarında çağrılabilir.")

    # Kalan derinlik eklenerek daha hızlı galibiyetler ödüllendirilir, daha geç yenilgiler tercih edilir
    winner = game.get_winner()
    if winner == valid_player:
        return WIN_SCORE + depth
    if winner != EMPTY:
        return -(WIN_SCORE + depth)
    return 0


def _score_window(cells: tuple[int, int, int, int], root_player: int, opponent: int) -> int:
    player_count = 0
    opponent_count = 0
    empty_count = 0

    for cell in cells:
        if cell == root_player:
            player_count += 1
        elif cell == opponent:
            opponent_count += 1
        else:
            empty_count += 1

    if player_count == CONNECT_N:
        return FOUR_WEIGHT
    if player_count == 3 and empty_count == 1:
        return THREE_WEIGHT
    if player_count == 2 and empty_count == 2:
        return TWO_WEIGHT

    # Rakibin 3'lü tehdidi kendi 3'lümüzden daha ağır cezalandırılır (savunma önceliği)
    if opponent_count == CONNECT_N:
        return -FOUR_WEIGHT
    if opponent_count == 3 and empty_count == 1:
        return -OPP_THREE_WEIGHT
    if opponent_count == 2 and empty_count == 2:
        return -OPP_TWO_WEIGHT

    return 0


def evaluate_board(game: ConnectFourGame, root_player: int) -> int:
    """Merkez sütun kontrolü ve 69 pencere ile tahtayı statik olarak puanlar."""
    valid_player = _validate_player(root_player)
    opponent = PLAYER_2 if valid_player == PLAYER_1 else PLAYER_1
    grid = game.get_board_copy()

    score = 0

    for r in range(ROWS):
        cell = grid[r][CENTER_COL]
        if cell == valid_player:
            score += CENTER_WEIGHT
        elif cell == opponent:
            score -= CENTER_WEIGHT

    for window in WINDOWS:
        cells = (
            grid[window[0][0]][window[0][1]],
            grid[window[1][0]][window[1][1]],
            grid[window[2][0]][window[2][1]],
            grid[window[3][0]][window[3][1]],
        )
        score += _score_window(cells, valid_player, opponent)

    return score
