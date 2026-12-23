"""Mevcut Oyun Motoru ve Alpha-Beta kullanan etkileşimli Connect Four terminal demosu.

Bu geçici betik, etkileşimli oyun ve günlük (log) kaydı için doğrudan mevcut
`src.game` ve `src.search` modüllerini içe aktarır.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[2]
DEMO_LOGS_DIR = REPO_DIR / "artifacts" / "member3_ga" / "demo_logs"
GA_WEIGHTS_PATH = REPO_DIR / "artifacts" / "member3_ga" / "ga_final_weights.json"
DEFAULT_LOG_PATH = DEMO_LOGS_DIR / "demo_default_weights_log.json"
EVOLVED_LOG_PATH = DEMO_LOGS_DIR / "demo_evolved_weights_log.json"

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.game import (  # noqa: E402
    COLS,
    EMPTY,
    PLAYER_1,
    PLAYER_2,
    ROWS,
    ConnectFourGame,
    GameEngineError,
    GameStatus,
)
from src.ga import load_weights  # noqa: E402
from src.search import (  # noqa: E402
    DEFAULT_WEIGHTS,
    MoveOrderingWeights,
    SearchResult,
    alphabeta_search,
    create_weighted_orderer,
)


class Ansi:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    WHITE = "\033[97m"
    BG_GRAY = "\033[100m"


def enable_windows_ansi() -> None:
    """Kullanılabilir olduğunda Windows konsollarında ANSI kaçış dizilerini etkinleştirir."""
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # Standart çıktı tutamacı (STD_OUTPUT_HANDLE)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def format_cell(cell: int, is_last: bool) -> str:
    if cell == PLAYER_1:
        symbol = f"{Ansi.BOLD}{Ansi.RED}X{Ansi.RESET}"
    elif cell == PLAYER_2:
        symbol = f"{Ansi.BOLD}{Ansi.YELLOW}O{Ansi.RESET}"
    else:
        symbol = f"{Ansi.DIM}.{Ansi.RESET}"

    if is_last:
        return f"[{symbol}]"
    return f" {symbol} "


def render_board(game: ConnectFourGame, human_player: int, ai_player: int) -> None:
    grid = game.get_board_copy()
    last_move = game.get_last_move()

    p1_tag = "You" if human_player == PLAYER_1 else "AI"
    p2_tag = "You" if human_player == PLAYER_2 else "AI"

    print()
    print(
        f"  {Ansi.BOLD}{Ansi.RED}X = Player 1 ({p1_tag}){Ansi.RESET}   "
        f"{Ansi.BOLD}{Ansi.YELLOW}O = Player 2 ({p2_tag}){Ansi.RESET}   "
        f"{Ansi.DIM}[ ] = Last Move{Ansi.RESET}"
    )
    print(f"  {Ansi.CYAN}" + "+---" * COLS + f"+{Ansi.RESET}")

    for r in range(ROWS):
        row_cells = []
        for c in range(COLS):
            is_last = last_move == (r, c)
            row_cells.append(format_cell(grid[r][c], is_last))
        print(f"  {Ansi.CYAN}|{Ansi.RESET}" + f"{Ansi.CYAN}|{Ansi.RESET}".join(row_cells) + f"{Ansi.CYAN}|{Ansi.RESET}")
        print(f"  {Ansi.CYAN}" + "+---" * COLS + f"+{Ansi.RESET}")

    col_labels = " ".join(f" {Ansi.BOLD}{Ansi.WHITE}{c}{Ansi.RESET} " for c in range(COLS))
    print(f"   {col_labels}")
    legal = game.get_legal_moves()
    print(f"  {Ansi.DIM}Move count: {game.get_move_count()} | Legal columns: {legal}{Ansi.RESET}")
    print()


def print_ai_metrics(result: SearchResult) -> int:
    stats = result.stats
    # Genişletilen iç düğüm = ziyaret edilen toplam düğüm - yaprak değerlendirme sayısı
    expanded_nodes = stats.visited_nodes - stats.evaluated_nodes

    print(f"  {Ansi.MAGENTA}{Ansi.BOLD}--- AI Move Search Metrics (DEFAULT_WEIGHTS) ---{Ansi.RESET}")
    print(f"  {Ansi.CYAN}Best Move      :{Ansi.RESET} {Ansi.BOLD}{result.best_move}{Ansi.RESET}")
    print(f"  {Ansi.CYAN}Minimax Score  :{Ansi.RESET} {result.best_score}")
    print(f"  {Ansi.CYAN}Visited Nodes  :{Ansi.RESET} {stats.visited_nodes}")
    print(f"  {Ansi.CYAN}Expanded Nodes :{Ansi.RESET} {expanded_nodes}")
    print(f"  {Ansi.CYAN}Evaluated Nodes:{Ansi.RESET} {stats.evaluated_nodes}")
    print(f"  {Ansi.CYAN}Cutoffs        :{Ansi.RESET} {stats.cutoffs}")
    print(
        f"  {Ansi.CYAN}Execution Time :{Ansi.RESET} "
        f"{stats.elapsed_time:.6f} s ({stats.elapsed_time * 1000.0:.2f} ms)"
    )
    print(f"  {Ansi.CYAN}Search Depth   :{Ansi.RESET} {stats.depth}")
    print(f"  {Ansi.MAGENTA}{'-' * 48}{Ansi.RESET}")
    return expanded_nodes


def build_summary(ai_turns: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(ai_turns)
    if count == 0:
        return {
            "total_ai_turns": 0,
            "total_visited_nodes": 0,
            "mean_visited_nodes": 0.0,
            "total_expanded_nodes": 0,
            "mean_expanded_nodes": 0.0,
            "total_evaluated_nodes": 0,
            "mean_evaluated_nodes": 0.0,
            "total_cutoffs": 0,
            "mean_cutoffs": 0.0,
            "total_execution_time_sec": 0.0,
            "mean_execution_time_sec": 0.0,
        }

    total_visited = sum(t["visited_nodes"] for t in ai_turns)
    total_expanded = sum(t["expanded_nodes"] for t in ai_turns)
    total_evaluated = sum(t["evaluated_nodes"] for t in ai_turns)
    total_cutoffs = sum(t["cutoffs"] for t in ai_turns)
    total_time = sum(t["execution_time_sec"] for t in ai_turns)

    return {
        "total_ai_turns": count,
        "total_visited_nodes": total_visited,
        "mean_visited_nodes": round(total_visited / count, 4),
        "total_expanded_nodes": total_expanded,
        "mean_expanded_nodes": round(total_expanded / count, 4),
        "total_evaluated_nodes": total_evaluated,
        "mean_evaluated_nodes": round(total_evaluated / count, 4),
        "total_cutoffs": total_cutoffs,
        "mean_cutoffs": round(total_cutoffs / count, 4),
        "total_execution_time_sec": round(total_time, 6),
        "mean_execution_time_sec": round(total_time / count, 6),
    }


def save_session_log(log_path: Path, session_data: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        try:
            existing = json.loads(log_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {"sessions": []}
        if not isinstance(existing, dict) or not isinstance(existing.get("sessions"), list):
            existing = {"sessions": []}
    else:
        existing = {"sessions": []}

    sessions: list[dict[str, Any]] = existing["sessions"]
    session_id = session_data["session_id"]
    replaced = False
    # Aynı session_id varsa mevcut kaydı yerinde güncelle; yoksa yeni oturum olarak ekle
    for idx, item in enumerate(sessions):
        if item.get("session_id") == session_id:
            sessions[idx] = session_data
            replaced = True
            break
    if not replaced:
        sessions.append(session_data)

    log_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


def prompt_depth(initial_depth: int | None) -> int:
    if initial_depth is not None:
        if initial_depth < 1:
            raise ValueError("Search depth must be >= 1.")
        return initial_depth

    while True:
        raw = input(f"Enter Search Depth [default: 4]: ").strip()
        if raw == "":
            return 4
        try:
            depth = int(raw)
            if depth >= 1:
                return depth
        except ValueError:
            pass
        print(f"{Ansi.RED}Please enter a positive integer (e.g. 3, 4, 5).{Ansi.RESET}")


def prompt_human_first(starter: str | None) -> bool:
    if starter is not None:
        return starter == "human"

    while True:
        raw = input("Who plays first? [1] Human (X)  [2] AI (X) [default: 1]: ").strip()
        if raw in ("", "1"):
            return True
        if raw == "2":
            return False
        print(f"{Ansi.RED}Please enter 1 or 2.{Ansi.RESET}")


def prompt_human_move(game: ConnectFourGame) -> int | None:
    legal = game.get_legal_moves()
    while True:
        raw = input(f"Your turn! Choose column {legal} (or 'q' to quit): ").strip().lower()
        if raw in ("q", "quit", "exit"):
            return None
        try:
            col = int(raw)
        except ValueError:
            print(f"{Ansi.RED}Invalid input. Enter a column number from {legal}.{Ansi.RESET}")
            continue

        if not game.is_valid_move(col):
            print(f"{Ansi.RED}Column {col} is not valid. Legal columns: {legal}.{Ansi.RESET}")
            continue
        return col


def run_demo(
    depth: int,
    human_first: bool,
    log_path: Path,
    weights: MoveOrderingWeights = DEFAULT_WEIGHTS,
    weights_label: str = "DEFAULT_WEIGHTS",
) -> None:
    enable_windows_ansi()

    print(f"\n{Ansi.BOLD}{Ansi.GREEN}=== EvoSearch AI – Connect Four Interactive Demo ==={Ansi.RESET}")
    print(f"Using {weights_label}: {weights.to_vector()}")
    print(f"Search Depth: {depth} | Log File: {log_path}")

    human_player = PLAYER_1 if human_first else PLAYER_2
    ai_player = PLAYER_2 if human_first else PLAYER_1

    game = ConnectFourGame(starting_player=PLAYER_1)
    orderer = create_weighted_orderer(weights)
    move_sequence: list[int] = []
    ai_turns: list[dict[str, Any]] = []

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session_data: dict[str, Any] = {
        "session_id": session_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "starting_player": PLAYER_1,
        "human_player": human_player,
        "ai_player": ai_player,
        "search_depth": depth,
        "weights_name": weights_label,
        "weights": list(weights.to_vector()),
        "status": "IN_PROGRESS",
        "full_move_sequence": move_sequence,
        "ai_turns": ai_turns,
        "summary": build_summary(ai_turns),
    }

    render_board(game, human_player, ai_player)

    aborted = False
    try:
        while not game.is_terminal():
            current = game.get_current_player()
            if current == human_player:
                col = prompt_human_move(game)
                if col is None:
                    aborted = True
                    break
                try:
                    game.make_move(col)
                    move_sequence.append(col)
                except GameEngineError as exc:
                    print(f"{Ansi.RED}Move rejected: {exc}{Ansi.RESET}")
                    continue
                render_board(game, human_player, ai_player)
            else:
                moves_before_ai = move_sequence.copy()
                print(f"{Ansi.YELLOW}AI is thinking (depth={depth})...{Ansi.RESET}")
                result = alphabeta_search(game, depth=depth, move_orderer=orderer)
                if result.best_move is None:
                    break

                expanded_nodes = print_ai_metrics(result)
                turn_record = {
                    "turn_index": len(ai_turns) + 1,
                    "ply_count": len(moves_before_ai),
                    "starting_player": PLAYER_1,
                    "moves_before_ai": moves_before_ai,
                    "ai_player": ai_player,
                    "depth": result.stats.depth,
                    "best_move": result.best_move,
                    "minimax_score": result.best_score,
                    "visited_nodes": result.stats.visited_nodes,
                    "expanded_nodes": expanded_nodes,
                    "evaluated_nodes": result.stats.evaluated_nodes,
                    "cutoffs": result.stats.cutoffs,
                    "execution_time_sec": result.stats.elapsed_time,
                }
                ai_turns.append(turn_record)

                game.make_move(result.best_move)
                move_sequence.append(result.best_move)

                # Olası erken çıkışta veri kaybını önlemek için her AI hamlesinden sonra oturum diske yazılır
                session_data["summary"] = build_summary(ai_turns)
                save_session_log(log_path, session_data)
                render_board(game, human_player, ai_player)
    except KeyboardInterrupt:
        aborted = True
        print(f"\n{Ansi.YELLOW}Game interrupted by user.{Ansi.RESET}")

    status = game.get_status()
    if aborted:
        session_data["status"] = "ABORTED_BY_USER"
        print(f"{Ansi.YELLOW}Session ended early. Recorded {len(ai_turns)} AI turns.{Ansi.RESET}")
    elif status is GameStatus.DRAW:
        session_data["status"] = "DRAW"
        print(f"{Ansi.CYAN}{Ansi.BOLD}Result: Draw! All 42 cells filled.{Ansi.RESET}")
    else:
        winner = game.get_winner()
        session_data["status"] = status.value
        if winner == human_player:
            print(f"{Ansi.GREEN}{Ansi.BOLD}Result: Congratulations, you won!{Ansi.RESET}")
        else:
            print(f"{Ansi.RED}{Ansi.BOLD}Result: AI won!{Ansi.RESET}")

    session_data["summary"] = build_summary(ai_turns)
    save_session_log(log_path, session_data)

    summary = session_data["summary"]
    print(f"\n{Ansi.BOLD}=== Match Summary ({weights_label}) ==={Ansi.RESET}")
    print(f"  Total AI Turns       : {summary['total_ai_turns']}")
    print(f"  Total Visited Nodes  : {summary['total_visited_nodes']} (mean: {summary['mean_visited_nodes']})")
    print(f"  Total Expanded Nodes : {summary['total_expanded_nodes']} (mean: {summary['mean_expanded_nodes']})")
    print(f"  Total Cutoffs        : {summary['total_cutoffs']} (mean: {summary['mean_cutoffs']})")
    print(f"  Total AI Time        : {summary['total_execution_time_sec']:.6f} s")
    print(f"  Saved Log            : {log_path}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Connect Four Terminal Demo (DEFAULT_WEIGHTS or GA D2)")
    parser.add_argument("--depth", type=int, default=None, help="Alpha-Beta search depth (default: 4)")
    parser.add_argument(
        "--starter",
        choices=["human", "ai"],
        default=None,
        help="Who plays first: human or ai",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="default",
        help="Weights preset ('default', 'ga') or path to a saved weights JSON file (default: default)",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional path to JSON log file (defaults to artifacts/member3_ga/demo_logs/...)",
    )
    return parser.parse_args()


def _resolve_weights_and_log(weights_arg: str, log_arg: Path | None) -> tuple[MoveOrderingWeights, str, Path]:
    lower = weights_arg.strip().lower()
    if lower == "default":
        return DEFAULT_WEIGHTS, "DEFAULT_WEIGHTS", log_arg or DEFAULT_LOG_PATH
    if lower == "ga":
        return load_weights(GA_WEIGHTS_PATH), "GA_D2_SEED_101", log_arg or EVOLVED_LOG_PATH
    custom_path = Path(weights_arg)
    return load_weights(custom_path), f"CUSTOM({custom_path.name})", log_arg or EVOLVED_LOG_PATH


def main() -> None:
    enable_windows_ansi()
    args = parse_args()
    weights, weights_label, log_path = _resolve_weights_and_log(args.weights, args.log)
    depth = prompt_depth(args.depth)
    human_first = prompt_human_first(args.starter)
    run_demo(
        depth=depth,
        human_first=human_first,
        log_path=log_path,
        weights=weights,
        weights_label=weights_label,
    )


if __name__ == "__main__":
    main()
