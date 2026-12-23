"""EvoSearch AI için adil, rol değişimli Connect Four turnuvası (Aşama 9, Adım 10).

``ga_frozen`` (D2, seed=101) yöntemini, aynı ve ayna simetrisinden arındırılmış
4 katmanlı (4-ply) yasal açılışlar üzerinde eşit sabit arama derinliğinde 5 protokol
temel yönteminin tamamıyla karşılaştırır; her açılış rol değişimiyle iki kez oynanır
(GA hem PLAYER_1 hem PLAYER_2 olarak).

``src/game``, ``src/search`` veya ``src/ga`` modüllerini değiştirmeden yalnızca
``ConnectFourGame.get_winner()`` ve ``ConnectFourGame.is_draw()`` arayüzlerini kullanır.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src.experiments.positions import compute_file_sha256
from src.experiments.runner import (
    DEFAULT_FULL_OUTPUT_DIR,
    DEFAULT_FULL_RANDOM_SEEDS,
    DEFAULT_SMOKE_OUTPUT_DIR,
    DEFAULT_SMOKE_RANDOM_SEEDS,
    FROZEN_GA_TRAINING_SEED,
    FROZEN_GA_WEIGHTS_RELPATH,
    collect_environment_metadata,
    compute_expanded_nodes,
    load_frozen_ga_weights,
    make_seeded_random_orderer,
)
from src.ga import canonical_board_key
from src.game import COLS, EMPTY, PLAYER_1, PLAYER_2, ConnectFourGame
from src.search import (
    DEFAULT_WEIGHTS,
    MoveOrderer,
    MoveOrderingWeights,
    alphabeta_search,
    center_first_orderer,
    create_weighted_orderer,
    minimax_search,
)

TOURNAMENT_OPPONENTS: Final[tuple[str, ...]] = (
    "handcrafted",
    "center_first",
    "alphabeta_default",
    "random_ordering",
    "minimax",
)

DEFAULT_OPENINGS_SEED: Final[int] = 9101
DEFAULT_OPENING_PLIES: Final[int] = 4
DEFAULT_TOURNAMENT_OPENINGS_FULL: Final[int] = 40
DEFAULT_TOURNAMENT_DEPTH_FULL: Final[int] = 4

TOURNAMENT_GAME_FIELDNAMES: Final[tuple[str, ...]] = (
    "run_id",
    "game_index",
    "opening_id",
    "opening_moves",
    "opponent",
    "depth",
    "ga_player",
    "opponent_player",
    "ga_training_seed",
    "opponent_ordering_seed",
    "winner",
    "is_draw",
    "ga_outcome",
    "ga_points",
    "total_plies",
    "ga_moves",
    "opponent_moves",
    "ga_total_expanded",
    "opponent_total_expanded",
    "ga_total_time_ms",
    "opponent_total_time_ms",
)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _relative_or_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


@dataclass(frozen=True)
class TournamentOpening:
    """Yasal, bitiş durumu olmayan ve ayna simetrisinden arındırılmış tekil açılış dizisi."""

    opening_id: str
    moves: tuple[int, ...]

    def to_game(self) -> ConnectFourGame:
        game = ConnectFourGame(starting_player=PLAYER_1)
        for col in self.moves:
            game.make_move(col)
        if game.is_terminal():
            raise ValueError(f"Opening {self.opening_id!r} ended in a terminal state.")
        return game

    def to_dict(self) -> dict[str, Any]:
        return {"opening_id": self.opening_id, "moves": list(self.moves)}


def generate_tournament_openings(
    num_openings: int = DEFAULT_TOURNAMENT_OPENINGS_FULL,
    *,
    openings_seed: int = DEFAULT_OPENINGS_SEED,
    opening_plies: int = DEFAULT_OPENING_PLIES,
) -> tuple[TournamentOpening, ...]:
    """7 sütunun tamamını kapsayan, benzersiz, yasal, bitiş durumu olmayan ve ayna simetrisinden arındırılmış açılışlar üretir."""
    if isinstance(num_openings, bool) or not isinstance(num_openings, int) or num_openings < 1:
        raise ValueError(f"num_openings must be int >= 1, got {num_openings!r}.")
    if isinstance(opening_plies, bool) or not isinstance(opening_plies, int) or opening_plies < 1:
        raise ValueError(f"opening_plies must be int >= 1, got {opening_plies!r}.")

    rng = random.Random(openings_seed)
    openings: list[TournamentOpening] = []
    seen_keys: set[Any] = set()
    attempts = 0
    max_attempts = max(5000, num_openings * 200)

    while len(openings) < num_openings:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Could not generate {num_openings} unique openings after {max_attempts} attempts.")

        # İlk hamle sütununu 0..COLS-1 arasında döngüsel seçerek tüm başlangıç sütunlarını dengeli kapsa
        first_col = len(openings) % COLS
        game = ConnectFourGame(starting_player=PLAYER_1)
        moves = [first_col]
        game.make_move(first_col)

        aborted = False
        for _ in range(opening_plies - 1):
            if game.is_terminal():
                aborted = True
                break
            col = rng.choice(game.get_legal_moves())
            game.make_move(col)
            moves.append(col)

        if aborted or game.is_terminal():
            continue

        # Yatay ayna simetrisine sahip eşdeğer tahtaları tekilleştirmek için kanonik anahtar kullan
        ckey = canonical_board_key(game)
        if ckey in seen_keys:
            continue
        seen_keys.add(ckey)
        openings.append(
            TournamentOpening(
                opening_id=f"open_{len(openings):03d}",
                moves=tuple(moves),
            )
        )

    return tuple(openings)


def derive_tournament_ply_seed(
    opponent_ordering_seed: int,
    opening_id: str,
    ga_player: int,
    ply: int,
) -> int:
    """Turnuva maçı sırasında random_ordering için katman (ply) bazında deterministik RNG tohumu türetir."""
    payload = f"{opponent_ordering_seed}:{opening_id}:gaP{ga_player}:ply{ply}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


@dataclass(frozen=True)
class TournamentGameRow:
    """ga_frozen perspektifinden tamamlanmış tekil maç kaydı."""

    run_id: str
    game_index: int
    opening_id: str
    opening_moves: str
    opponent: str
    depth: int
    ga_player: int
    opponent_player: int
    ga_training_seed: int
    opponent_ordering_seed: int | None
    winner: int
    is_draw: bool
    ga_outcome: str
    ga_points: float
    total_plies: int
    ga_moves: int
    opponent_moves: int
    ga_total_expanded: int
    opponent_total_expanded: int
    ga_total_time_ms: float
    opponent_total_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "game_index": self.game_index,
            "opening_id": self.opening_id,
            "opening_moves": self.opening_moves,
            "opponent": self.opponent,
            "depth": self.depth,
            "ga_player": self.ga_player,
            "opponent_player": self.opponent_player,
            "ga_training_seed": self.ga_training_seed,
            "opponent_ordering_seed": "" if self.opponent_ordering_seed is None else self.opponent_ordering_seed,
            "winner": self.winner,
            "is_draw": self.is_draw,
            "ga_outcome": self.ga_outcome,
            "ga_points": self.ga_points,
            "total_plies": self.total_plies,
            "ga_moves": self.ga_moves,
            "opponent_moves": self.opponent_moves,
            "ga_total_expanded": self.ga_total_expanded,
            "opponent_total_expanded": self.opponent_total_expanded,
            "ga_total_time_ms": round(self.ga_total_time_ms, 6),
            "opponent_total_time_ms": round(self.opponent_total_time_ms, 6),
        }


def play_single_tournament_game(
    opening: TournamentOpening,
    *,
    opponent: str,
    depth: int,
    ga_player: int,
    ga_orderer: MoveOrderer,
    handcrafted_orderer: MoveOrderer,
    run_id: str,
    game_index: int,
    ga_training_seed: int = FROZEN_GA_TRAINING_SEED,
    opponent_ordering_seed: int | None = None,
) -> TournamentGameRow:
    """``opening`` başlangıcından itibaren eşit sabit ``depth`` ile tam bir Connect Four maçı oynar."""
    if opponent not in TOURNAMENT_OPPONENTS:
        raise ValueError(f"Unknown opponent {opponent!r}; expected one of {TOURNAMENT_OPPONENTS}.")
    if ga_player not in (PLAYER_1, PLAYER_2):
        raise ValueError(f"ga_player must be PLAYER_1 or PLAYER_2, got {ga_player!r}.")
    if opponent == "random_ordering" and opponent_ordering_seed is None:
        raise ValueError("random_ordering opponent requires opponent_ordering_seed.")
    if opponent != "random_ordering" and opponent_ordering_seed is not None:
        raise ValueError(f"Deterministic opponent {opponent!r} must not receive opponent_ordering_seed.")

    opponent_player = PLAYER_2 if ga_player == PLAYER_1 else PLAYER_1
    game = opening.to_game()
    ply = game.get_move_count()

    ga_moves = 0
    opp_moves = 0
    ga_exp = 0
    opp_exp = 0
    ga_time_ms = 0.0
    opp_time_ms = 0.0

    # Arama fonksiyonlarının tahta durumunu yan etkiyle değiştirmemesi için her hamlede kopya tahta geçir
    while not game.is_terminal():
        cur = game.get_current_player()
        if cur == ga_player:
            res = alphabeta_search(game.clone(), depth=depth, move_orderer=ga_orderer)
            ga_moves += 1
            ga_exp += compute_expanded_nodes(res.stats)
            ga_time_ms += res.stats.elapsed_time * 1000.0
        else:
            if opponent == "handcrafted":
                res = alphabeta_search(game.clone(), depth=depth, move_orderer=handcrafted_orderer)
            elif opponent == "center_first":
                res = alphabeta_search(game.clone(), depth=depth, move_orderer=center_first_orderer)
            elif opponent == "alphabeta_default":
                res = alphabeta_search(game.clone(), depth=depth, move_orderer=None)
            elif opponent == "random_ordering":
                assert opponent_ordering_seed is not None
                ply_seed = derive_tournament_ply_seed(opponent_ordering_seed, opening.opening_id, ga_player, ply)
                rand_ord = make_seeded_random_orderer(ply_seed)
                res = alphabeta_search(game.clone(), depth=depth, move_orderer=rand_ord)
            elif opponent == "minimax":
                res = minimax_search(game.clone(), depth=depth)
            else:
                raise ValueError(opponent)

            opp_moves += 1
            opp_exp += compute_expanded_nodes(res.stats)
            opp_time_ms += res.stats.elapsed_time * 1000.0

        assert res.best_move is not None
        game.make_move(res.best_move)
        ply += 1

    # Maç sonucunu ve puanlamayı (galibiyet=1.0, beraberlik=0.5, mağlubiyet=0.0) GA perspektifinden kaydet
    winner = game.get_winner()
    is_draw = game.is_draw()
    if is_draw:
        assert winner == EMPTY
        ga_outcome = "draw"
        ga_points = 0.5
    elif winner == ga_player:
        ga_outcome = "win"
        ga_points = 1.0
    else:
        assert winner == opponent_player
        ga_outcome = "loss"
        ga_points = 0.0

    return TournamentGameRow(
        run_id=run_id,
        game_index=game_index,
        opening_id=opening.opening_id,
        opening_moves="-".join(str(c) for c in opening.moves),
        opponent=opponent,
        depth=depth,
        ga_player=ga_player,
        opponent_player=opponent_player,
        ga_training_seed=ga_training_seed,
        opponent_ordering_seed=opponent_ordering_seed,
        winner=winner,
        is_draw=is_draw,
        ga_outcome=ga_outcome,
        ga_points=ga_points,
        total_plies=ply,
        ga_moves=ga_moves,
        opponent_moves=opp_moves,
        ga_total_expanded=ga_exp,
        opponent_total_expanded=opp_exp,
        ga_total_time_ms=ga_time_ms,
        opponent_total_time_ms=opp_time_ms,
    )


def summarize_tournament_rows(rows: Sequence[TournamentGameRow]) -> list[dict[str, Any]]:
    """Her rakip için G/B/M, Galibiyet Oranı = W/N, Skor Oranı = (W + 0.5D)/N ve rol kırılımını hesaplar."""
    by_opp: dict[str, list[TournamentGameRow]] = {}
    for r in rows:
        by_opp.setdefault(r.opponent, []).append(r)

    summaries: list[dict[str, Any]] = []
    for opp in TOURNAMENT_OPPONENTS:
        games = by_opp.get(opp, [])
        if not games:
            continue
        n = len(games)
        wins = sum(1 for g in games if g.ga_outcome == "win")
        draws = sum(1 for g in games if g.ga_outcome == "draw")
        losses = sum(1 for g in games if g.ga_outcome == "loss")
        p1_games = [g for g in games if g.ga_player == PLAYER_1]
        p2_games = [g for g in games if g.ga_player == PLAYER_2]
        ga_moves_tot = sum(g.ga_moves for g in games)
        opp_moves_tot = sum(g.opponent_moves for g in games)
        ga_exp_tot = sum(g.ga_total_expanded for g in games)
        opp_exp_tot = sum(g.opponent_total_expanded for g in games)

        summaries.append(
            {
                "opponent": opp,
                "depth": games[0].depth,
                "games_total": n,
                "ga_wins": wins,
                "draws": draws,
                "ga_losses": losses,
                "win_rate": round(wins / n, 6),
                "win_rate_pct": round((wins / n) * 100.0, 2),
                "score_rate": round((wins + 0.5 * draws) / n, 6),
                "score_rate_pct": round(((wins + 0.5 * draws) / n) * 100.0, 2),
                "ga_as_p1_w": sum(1 for g in p1_games if g.ga_outcome == "win"),
                "ga_as_p1_d": sum(1 for g in p1_games if g.ga_outcome == "draw"),
                "ga_as_p1_l": sum(1 for g in p1_games if g.ga_outcome == "loss"),
                "ga_as_p2_w": sum(1 for g in p2_games if g.ga_outcome == "win"),
                "ga_as_p2_d": sum(1 for g in p2_games if g.ga_outcome == "draw"),
                "ga_as_p2_l": sum(1 for g in p2_games if g.ga_outcome == "loss"),
                "avg_plies": round(sum(g.total_plies for g in games) / n, 2),
                "ga_mean_expanded_per_move": round(ga_exp_tot / ga_moves_tot, 4) if ga_moves_tot else 0.0,
                "opp_mean_expanded_per_move": round(opp_exp_tot / opp_moves_tot, 4) if opp_moves_tot else 0.0,
            }
        )
    return summaries


def run_tournament_experiment(
    *,
    output_dir: str | Path,
    opponents: Sequence[str] = TOURNAMENT_OPPONENTS,
    num_openings: int = DEFAULT_TOURNAMENT_OPENINGS_FULL,
    depth: int = DEFAULT_TOURNAMENT_DEPTH_FULL,
    openings_seed: int = DEFAULT_OPENINGS_SEED,
    opening_plies: int = DEFAULT_OPENING_PLIES,
    random_seeds: Sequence[int] = DEFAULT_FULL_RANDOM_SEEDS,
    run_id: str | None = None,
    mode: str = "smoke",
    ga_weights_path: str | Path | None = None,
    cli_command: Sequence[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """ga_frozen yöntemini seçilen tüm rakiplerle karşılaştıran adil, rol değişimli turnuvayı çalıştırır."""
    t_overall = time.perf_counter()
    if not opponents:
        raise ValueError("opponents must be non-empty.")
    for opp in opponents:
        if opp not in TOURNAMENT_OPPONENTS:
            raise ValueError(f"Unknown opponent {opp!r}; expected one of {TOURNAMENT_OPPONENTS}.")
    if "random_ordering" in opponents and not random_seeds:
        raise ValueError("random_ordering opponent requires non-empty random_seeds.")

    repo_root = _default_repo_root()
    weights_path = (
        Path(ga_weights_path)
        if ga_weights_path is not None
        else repo_root / FROZEN_GA_WEIGHTS_RELPATH
    )
    ga_weights: MoveOrderingWeights = load_frozen_ga_weights(weights_path, verify_documented_d2_seed101=True)
    ga_weights_sha = compute_file_sha256(weights_path)
    ga_orderer = create_weighted_orderer(ga_weights)
    handcrafted_orderer = create_weighted_orderer(DEFAULT_WEIGHTS)

    openings = generate_tournament_openings(
        num_openings=num_openings,
        openings_seed=openings_seed,
        opening_plies=opening_plies,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resolved_run_id = run_id.strip() if run_id is not None and run_id.strip() else f"tournament_{mode}_{stamp}"
    run_dir = Path(output_dir) / resolved_run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing tournament directory: {run_dir}. Choose a new --run-id."
        )
    run_dir.mkdir(parents=True, exist_ok=False)

    openings_path = run_dir / "openings.json"
    games_csv_path = run_dir / "tournament_games.csv"
    summary_csv_path = run_dir / "tournament_summary.csv"
    meta_path = run_dir / "metadata.json"

    openings_payload = {
        "openings_seed": openings_seed,
        "opening_plies": opening_plies,
        "num_openings": len(openings),
        "openings": [op.to_dict() for op in openings],
    }
    openings_path.write_text(json.dumps(openings_payload, indent=2) + "\n", encoding="utf-8")
    openings_sha = compute_file_sha256(openings_path)

    expected_games = len(openings) * 2 * len(opponents)
    started_utc = datetime.now(timezone.utc).isoformat()

    metadata: dict[str, Any] = {
        "run_id": resolved_run_id,
        "mode": mode,
        "status": "IN_PROGRESS",
        "started_utc": started_utc,
        "finished_utc": None,
        "command": list(cli_command) if cli_command is not None else list(sys.argv),
        "environment": collect_environment_metadata(repo_root),
        "ga_weights": {
            "path": _relative_or_posix(weights_path, repo_root),
            "training_seed": FROZEN_GA_TRAINING_SEED,
            "file_sha256": ga_weights_sha,
        },
        "protocol": {
            "depth": depth,
            "opponents": list(opponents),
            "num_openings": len(openings),
            "opening_plies": opening_plies,
            "openings_seed": openings_seed,
            "openings_file_sha256": openings_sha,
            "swapped_roles_per_opening": 2,
            "games_per_opponent": len(openings) * 2,
            "total_expected_games": expected_games,
            "random_ordering_seeds_rotated": list(random_seeds) if "random_ordering" in opponents else [],
        },
        "verification": {
            "expected_games": expected_games,
            "actual_games": 0,
            "unique_keys_verified": False,
        },
        "outputs": {
            "openings_json": _relative_or_posix(openings_path, repo_root),
            "tournament_games_csv": _relative_or_posix(games_csv_path, repo_root),
            "tournament_summary_csv": _relative_or_posix(summary_csv_path, repo_root),
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    rows: list[TournamentGameRow] = []
    game_index = 0

    for opp in opponents:
        t_opp = time.perf_counter()
        if verbose:
            print(f"Playing {len(openings) * 2} swapped-role games (d={depth}): ga_frozen vs {opp}...", flush=True)
        # İlk hamle avantajını sıfırlamak için her açılışı GA hem PLAYER_1 hem PLAYER_2 olacak şekilde iki kez oynat
        for op_idx, opening in enumerate(openings):
            opp_seed = int(random_seeds[op_idx % len(random_seeds)]) if opp == "random_ordering" else None
            for ga_player in (PLAYER_1, PLAYER_2):
                row = play_single_tournament_game(
                    opening,
                    opponent=opp,
                    depth=depth,
                    ga_player=ga_player,
                    ga_orderer=ga_orderer,
                    handcrafted_orderer=handcrafted_orderer,
                    run_id=resolved_run_id,
                    game_index=game_index,
                    ga_training_seed=FROZEN_GA_TRAINING_SEED,
                    opponent_ordering_seed=opp_seed,
                )
                rows.append(row)
                game_index += 1

        if verbose:
            opp_rows = [r for r in rows if r.opponent == opp]
            w = sum(1 for r in opp_rows if r.ga_outcome == "win")
            d = sum(1 for r in opp_rows if r.ga_outcome == "draw")
            l = sum(1 for r in opp_rows if r.ga_outcome == "loss")
            sr = ((w + 0.5 * d) / len(opp_rows)) * 100.0
            print(
                f"  -> vs {opp}: {w}W / {d}D / {l}L | Score={sr:.2f}% | elapsed={time.perf_counter() - t_opp:.2f}s",
                flush=True,
            )

    seen_keys: set[tuple[Any, ...]] = set()
    for r in rows:
        key = (r.run_id, r.opponent, r.opening_id, r.ga_player)
        if key in seen_keys:
            raise RuntimeError(f"Duplicate tournament game key: {key!r}.")
        seen_keys.add(key)

    if len(rows) != expected_games:
        raise RuntimeError(f"Game count mismatch: expected {expected_games}, got {len(rows)}.")

    with games_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(TOURNAMENT_GAME_FIELDNAMES))
        writer.writeheader()
        for r in rows:
            writer.writerow(r.to_dict())

    summaries = summarize_tournament_rows(rows)
    if summaries:
        with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)

    metadata["status"] = "COMPLETED"
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["elapsed_wall_sec"] = round(time.perf_counter() - t_overall, 4)
    metadata["verification"] = {
        "expected_games": expected_games,
        "actual_games": len(rows),
        "unique_keys_verified": True,
    }
    metadata["summary_by_opponent"] = summaries
    metadata["outputs"]["tournament_games_bytes"] = games_csv_path.stat().st_size
    metadata["outputs"]["tournament_summary_bytes"] = summary_csv_path.stat().st_size

    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a fair swapped-role Connect Four tournament (defaults to 1-opening smoke pair)."
    )
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--opponents", nargs="+", choices=TOURNAMENT_OPPONENTS, default=list(TOURNAMENT_OPPONENTS))
    parser.add_argument("--num-openings", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--openings-seed", type=int, default=DEFAULT_OPENINGS_SEED)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Adil, rol değişimli Connect Four turnuvası için CLI giriş noktası."""
    args = _build_arg_parser().parse_args(argv)
    is_full = args.mode == "full"

    num_openings = args.num_openings if args.num_openings is not None else (
        DEFAULT_TOURNAMENT_OPENINGS_FULL if is_full else 1
    )
    depth = args.depth if args.depth is not None else (DEFAULT_TOURNAMENT_DEPTH_FULL if is_full else 2)
    random_seeds = tuple(args.random_seeds) if args.random_seeds is not None else (
        DEFAULT_FULL_RANDOM_SEEDS if is_full else DEFAULT_SMOKE_RANDOM_SEEDS
    )
    output_dir = args.output_dir if args.output_dir is not None else (
        DEFAULT_FULL_OUTPUT_DIR if is_full else DEFAULT_SMOKE_OUTPUT_DIR
    )
    cli_cmd = (
        ["python", "-m", "src.experiments.tournament", *list(argv)]
        if argv is not None
        else ["python", "-m", "src.experiments.tournament", *sys.argv[1:]]
    )

    meta = run_tournament_experiment(
        output_dir=output_dir,
        opponents=tuple(args.opponents),
        num_openings=num_openings,
        depth=depth,
        openings_seed=args.openings_seed,
        random_seeds=random_seeds,
        run_id=args.run_id,
        mode=args.mode,
        cli_command=cli_cmd,
        verbose=not args.quiet,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
