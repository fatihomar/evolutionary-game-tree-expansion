"""Tekdüze kümülatif zaman bütçesi altında ulaşılabilir arama derinliği (Aşama 9, Adım 9).

``src/search/`` modülünü değiştirmeden dondurulmuş Connect Four konumları üzerinde
kümülatif Yinelemeli Derinleştirme (Iterative Deepening; depth = 1, 2, ...,
min(depth_cap, 42 - move_count)) çalıştırır. ``minimax_search`` ve
``alphabeta_search`` arama ortasında kesme (interruption) kancasına sahip olmadığı
için ``budget_ms`` sınırını aşan derinlik çağrısı döngü durmadan önce tamamlanır;
``achieved_depth`` kesin olarak yalnızca ``budget_ms`` içinde tamamlanan son
derinliği sayar (derinlik 1 bütçeyi aşarsa 0) ve ``overshoot_ms`` aşılan tam fazla
süreyi kaydeder.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src.experiments.positions import (
    BenchmarkPosition,
    BenchmarkPositionSet,
    compute_file_sha256,
    load_position_set,
)
from src.experiments.runner import (
    ALGORITHMS,
    DEFAULT_FULL_DATASET_RELPATH,
    DEFAULT_FULL_OUTPUT_DIR,
    DEFAULT_FULL_RANDOM_SEEDS,
    DEFAULT_SMOKE_DATASET_RELPATH,
    DEFAULT_SMOKE_MAX_POSITIONS,
    DEFAULT_SMOKE_OUTPUT_DIR,
    DEFAULT_SMOKE_RANDOM_SEEDS,
    FROZEN_GA_TRAINING_SEED,
    FROZEN_GA_WEIGHTS_RELPATH,
    RunnerSpec,
    build_move_orderer,
    build_runner_specs,
    collect_environment_metadata,
    load_frozen_ga_weights,
)
from src.game import COLS, ROWS, ConnectFourGame
from src.search import MoveOrderer, MoveOrderingWeights, alphabeta_search, minimax_search

DEFAULT_BUDGET_MS: Final[float] = 10.0
DEFAULT_DEPTH_CAP: Final[int] = 8
DEFAULT_DEPTH_REPEATS_FULL: Final[int] = 3
DEFAULT_DEPTH_REPEATS_SMOKE: Final[int] = 2

DEPTH_BUDGET_FIELDNAMES: Final[tuple[str, ...]] = (
    "run_id",
    "position_id",
    "phase",
    "move_count",
    "max_possible_depth",
    "algorithm",
    "seed",
    "ordering_seed",
    "training_seed",
    "repeat",
    "budget_ms",
    "achieved_depth",
    "attempted_depth",
    "time_at_achieved_ms",
    "total_cumulative_ms",
    "overshoot_ms",
    "stopped_by_budget",
    "reached_depth_3_plus",
    "reached_depth_4_plus",
    "reached_cap",
)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _relative_or_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


@dataclass(frozen=True)
class DepthBudgetRow:
    """Sabit bir zaman bütçesi altındaki tekil kümülatif yinelemeli derinleştirme ölçümü."""

    run_id: str
    position_id: str
    phase: str
    move_count: int
    max_possible_depth: int
    algorithm: str
    seed: int | None
    ordering_seed: int | None
    training_seed: int | None
    repeat: int
    budget_ms: float
    achieved_depth: int
    attempted_depth: int
    time_at_achieved_ms: float
    total_cumulative_ms: float
    overshoot_ms: float
    stopped_by_budget: bool
    reached_depth_3_plus: bool
    reached_depth_4_plus: bool
    reached_cap: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "position_id": self.position_id,
            "phase": self.phase,
            "move_count": self.move_count,
            "max_possible_depth": self.max_possible_depth,
            "algorithm": self.algorithm,
            "seed": "" if self.seed is None else self.seed,
            "ordering_seed": "" if self.ordering_seed is None else self.ordering_seed,
            "training_seed": "" if self.training_seed is None else self.training_seed,
            "repeat": self.repeat,
            "budget_ms": round(self.budget_ms, 4),
            "achieved_depth": self.achieved_depth,
            "attempted_depth": self.attempted_depth,
            "time_at_achieved_ms": round(self.time_at_achieved_ms, 6),
            "total_cumulative_ms": round(self.total_cumulative_ms, 6),
            "overshoot_ms": round(self.overshoot_ms, 6),
            "stopped_by_budget": self.stopped_by_budget,
            "reached_depth_3_plus": self.reached_depth_3_plus,
            "reached_depth_4_plus": self.reached_depth_4_plus,
            "reached_cap": self.reached_cap,
        }


def measure_achievable_depth_single(
    game: ConnectFourGame,
    *,
    algorithm: str,
    run_id: str,
    position_id: str,
    phase: str,
    repeat: int = 1,
    budget_ms: float = DEFAULT_BUDGET_MS,
    depth_cap: int = DEFAULT_DEPTH_CAP,
    ordering_seed: int | None = None,
    training_seed: int | None = None,
    ga_weights: MoveOrderingWeights | None = None,
    precomputed_orderer: MoveOrderer | None = None,
) -> DepthBudgetRow:
    """``game`` üzerinde ``budget_ms`` içinde kümülatif olarak tamamlanan en büyük derinliği ölçer."""
    if isinstance(budget_ms, bool) or not isinstance(budget_ms, (int, float)) or budget_ms <= 0.0:
        raise ValueError(f"budget_ms must be > 0, got {budget_ms!r}.")
    if isinstance(depth_cap, bool) or not isinstance(depth_cap, int) or depth_cap < 1:
        raise ValueError(f"depth_cap must be int >= 1, got {depth_cap!r}.")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}.")

    move_count = game.get_move_count()
    remaining_cells = ROWS * COLS - move_count
    max_possible = 0 if game.is_terminal() else min(depth_cap, remaining_cells)

    resolved_seed: int | None
    if algorithm == "random_ordering":
        if ordering_seed is None:
            raise ValueError("random_ordering requires ordering_seed.")
        resolved_seed = ordering_seed
    elif algorithm == "ga_frozen":
        resolved_seed = FROZEN_GA_TRAINING_SEED if training_seed is None else training_seed
    else:
        resolved_seed = None

    achieved_depth = 0
    attempted_depth = 0
    cumulative_ms = 0.0
    time_at_achieved_ms = 0.0
    overshoot_ms = 0.0
    stopped_by_budget = False

    for d in range(1, max_possible + 1):
        # Hamle sıralayıcı oluşturma ve tahta kopyalamayı kümülatif arama bütçesi sayacının dışında tut
        if algorithm == "random_ordering":
            orderer = build_move_orderer(
                algorithm,
                position_id=position_id,
                depth=d,
                ordering_seed=ordering_seed,
            )
        elif precomputed_orderer is not None:
            orderer = precomputed_orderer
        else:
            orderer = build_move_orderer(
                algorithm,
                position_id=position_id,
                depth=d,
                ga_weights=ga_weights,
            )

        cloned = game.clone()
        if algorithm == "minimax":
            res = minimax_search(cloned, depth=d)
        else:
            res = alphabeta_search(cloned, depth=d, move_orderer=orderer)

        # Her derinliğin arama süresini kümülatif olarak ekle; bütçe aşılırsa yalnızca bütçe içinde biten son derinliği say
        cumulative_ms += res.stats.elapsed_time * 1000.0
        attempted_depth = d

        if cumulative_ms <= budget_ms:
            achieved_depth = d
            time_at_achieved_ms = cumulative_ms
        else:
            overshoot_ms = cumulative_ms - budget_ms
            stopped_by_budget = True
            break

    reached_cap = (not stopped_by_budget) and (achieved_depth == max_possible)
    return DepthBudgetRow(
        run_id=run_id,
        position_id=position_id,
        phase=phase,
        move_count=move_count,
        max_possible_depth=max_possible,
        algorithm=algorithm,
        seed=resolved_seed,
        ordering_seed=ordering_seed if algorithm == "random_ordering" else None,
        training_seed=resolved_seed if algorithm == "ga_frozen" else None,
        repeat=repeat,
        budget_ms=float(budget_ms),
        achieved_depth=achieved_depth,
        attempted_depth=attempted_depth,
        time_at_achieved_ms=time_at_achieved_ms,
        total_cumulative_ms=cumulative_ms,
        overshoot_ms=overshoot_ms,
        stopped_by_budget=stopped_by_budget,
        reached_depth_3_plus=achieved_depth >= 3,
        reached_depth_4_plus=achieved_depth >= 4,
        reached_cap=reached_cap,
    )


def _summarize_depth_rows(rows: Sequence[DepthBudgetRow]) -> list[dict[str, Any]]:
    """(spec, position) bazında medyan ulaşılan derinliği hesaplar, ardından algoritma bazında özetler."""
    grouped_pos: dict[tuple[str, int | None, int | None, str], list[DepthBudgetRow]] = {}
    for r in rows:
        key = (r.algorithm, r.ordering_seed, r.training_seed, r.position_id)
        grouped_pos.setdefault(key, []).append(r)

    # Zamanlama tekrarlarını konum bazında medyanla indirgeyerek aşırı uç değerlerin etkisini azalt
    by_algo: dict[str, list[tuple[float, float, float, bool]]] = {}
    for (algo, _os, _ts, _pid), pos_rows in grouped_pos.items():
        med_depth = float(statistics.median([x.achieved_depth for x in pos_rows]))
        med_cum = float(statistics.median([x.total_cumulative_ms for x in pos_rows]))
        med_over = float(statistics.median([x.overshoot_ms for x in pos_rows]))
        any_stopped = any(x.stopped_by_budget for x in pos_rows)
        by_algo.setdefault(algo, []).append((med_depth, med_cum, med_over, any_stopped))

    summaries: list[dict[str, Any]] = []
    for algo in ALGORITHMS:
        items = by_algo.get(algo, [])
        if not items:
            continue
        depths = [x[0] for x in items]
        cums = [x[1] for x in items]
        overs = [x[2] for x in items]
        n = len(depths)
        summaries.append(
            {
                "algorithm": algo,
                "position_seed_units": n,
                "mean_achieved_depth": round(sum(depths) / n, 4),
                "median_achieved_depth": round(float(statistics.median(depths)), 2),
                "min_achieved_depth": min(depths),
                "max_achieved_depth": max(depths),
                "pct_reaching_depth_3_plus": round(sum(1 for d in depths if d >= 3) / n * 100.0, 2),
                "pct_reaching_depth_4_plus": round(sum(1 for d in depths if d >= 4) / n * 100.0, 2),
                "mean_total_cumulative_ms": round(sum(cums) / n, 4),
                "mean_overshoot_ms": round(sum(overs) / n, 4),
                "max_overshoot_ms": round(max(overs), 4),
            }
        )
    return summaries


def run_achievable_depth_experiment(
    *,
    dataset_path: str | Path,
    output_dir: str | Path,
    budget_ms: float = DEFAULT_BUDGET_MS,
    depth_cap: int = DEFAULT_DEPTH_CAP,
    random_seeds: Sequence[int] = DEFAULT_FULL_RANDOM_SEEDS,
    repeats: int = DEFAULT_DEPTH_REPEATS_FULL,
    run_id: str | None = None,
    mode: str = "smoke",
    max_positions: int | None = None,
    algorithms: Sequence[str] = ALGORITHMS,
    ga_weights_path: str | Path | None = None,
    cli_command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Dengeli dönüşümlü kümülatif derinlik-bütçe değerlendirmesini çalıştırır ve ham CSV ile üst veriyi yazar."""
    t_overall = time.perf_counter()
    repo_root = _default_repo_root()
    ds_path = Path(dataset_path)
    pos_set: BenchmarkPositionSet = load_position_set(ds_path)
    ds_file_sha = compute_file_sha256(ds_path)

    positions: tuple[BenchmarkPosition, ...] = (
        pos_set.positions[:max_positions] if max_positions is not None else pos_set.positions
    )

    weights_path = (
        Path(ga_weights_path)
        if ga_weights_path is not None
        else repo_root / FROZEN_GA_WEIGHTS_RELPATH
    )
    ga_weights = load_frozen_ga_weights(weights_path, verify_documented_d2_seed101=True)
    ga_weights_sha = compute_file_sha256(weights_path)

    specs: list[RunnerSpec] = build_runner_specs(
        algorithms=algorithms,
        random_seeds=random_seeds,
        ga_weights=ga_weights,
        ga_training_seed=FROZEN_GA_TRAINING_SEED,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resolved_run_id = run_id.strip() if run_id is not None and run_id.strip() else f"depth_budget_{mode}_{stamp}"
    run_dir = Path(output_dir) / resolved_run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing run directory: {run_dir}. Choose a new --run-id."
        )
    run_dir.mkdir(parents=True, exist_ok=False)

    raw_csv_path = run_dir / "achievable_depth_raw.csv"
    summary_csv_path = run_dir / "achievable_depth_summary.csv"
    meta_path = run_dir / "metadata.json"

    expected_rows = len(positions) * len(specs) * repeats
    started_utc = datetime.now(timezone.utc).isoformat()

    metadata: dict[str, Any] = {
        "run_id": resolved_run_id,
        "mode": mode,
        "status": "IN_PROGRESS",
        "started_utc": started_utc,
        "finished_utc": None,
        "command": list(cli_command) if cli_command is not None else list(sys.argv),
        "environment": collect_environment_metadata(repo_root),
        "dataset": {
            "path": _relative_or_posix(ds_path, repo_root),
            "name": pos_set.name,
            "dataset_seed": pos_set.dataset_seed,
            "positions_used": len(positions),
            "content_sha256": pos_set.content_sha256,
            "file_sha256": ds_file_sha,
        },
        "ga_weights": {
            "path": _relative_or_posix(weights_path, repo_root),
            "training_seed": FROZEN_GA_TRAINING_SEED,
            "file_sha256": ga_weights_sha,
        },
        "protocol": {
            "budget_ms": float(budget_ms),
            "depth_cap": int(depth_cap),
            "cumulative_iterative_deepening": True,
            "budget_semantics": (
                "Cumulative iterative deepening starting at depth 1 (NOT a fresh budget per depth). "
                "Because src/search has no internal mid-search timeout interruption, the call that "
                "crosses budget_ms completes before halting; achieved_depth records strictly the last "
                "depth completed within budget_ms (0 if depth 1 exceeded budget_ms), and overshoot_ms "
                "records the exact excess time beyond budget_ms."
            ),
            "algorithms": list(algorithms),
            "runner_spec_ids": [s.spec_id for s in specs],
            "random_ordering_seeds": [s.ordering_seed for s in specs if s.algorithm == "random_ordering"],
            "warmup_positions": min(5, len(positions)),
            "repeats": repeats,
            "interleaved_rotation": True,
            "gc_collect_before_repeat": True,
        },
        "verification": {
            "expected_raw_rows": expected_rows,
            "actual_raw_rows": 0,
            "unique_keys_verified": False,
        },
        "outputs": {
            "achievable_depth_raw_csv": _relative_or_posix(raw_csv_path, repo_root),
            "achievable_depth_summary_csv": _relative_or_posix(summary_csv_path, repo_root),
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    games = [pos.to_game() for pos in positions]
    static_orderers: dict[str, MoveOrderer | None] = {}
    for spec in specs:
        if spec.algorithm != "random_ordering":
            static_orderers[spec.spec_id] = build_move_orderer(
                spec.algorithm,
                position_id="static",
                depth=1,
                ga_weights=spec.ga_weights,
            )

    # En fazla 5 konum üzerinde ısınma geçişi
    warmup_n = min(5, len(positions))
    for spec in specs:
        for idx in range(warmup_n):
            measure_achievable_depth_single(
                games[idx],
                algorithm=spec.algorithm,
                run_id=resolved_run_id,
                position_id=positions[idx].position_id,
                phase=positions[idx].phase,
                repeat=0,
                budget_ms=budget_ms,
                depth_cap=depth_cap,
                ordering_seed=spec.ordering_seed,
                training_seed=spec.training_seed,
                ga_weights=spec.ga_weights,
                precomputed_orderer=static_orderers.get(spec.spec_id),
            )

    # Sistematik zamanlama kaymasını azaltmak için her tekrarda algoritma sırasını kaydırarak dengeli çalıştır
    raw_rows: list[DepthBudgetRow] = []
    num_specs = len(specs)
    for rep in range(1, repeats + 1):
        gc.collect()
        shift = (rep - 1) % num_specs
        rotated_specs = specs[shift:] + specs[:shift]
        for spec in rotated_specs:
            for pos, game in zip(positions, games):
                row = measure_achievable_depth_single(
                    game,
                    algorithm=spec.algorithm,
                    run_id=resolved_run_id,
                    position_id=pos.position_id,
                    phase=pos.phase,
                    repeat=rep,
                    budget_ms=budget_ms,
                    depth_cap=depth_cap,
                    ordering_seed=spec.ordering_seed,
                    training_seed=spec.training_seed,
                    ga_weights=spec.ga_weights,
                    precomputed_orderer=static_orderers.get(spec.spec_id),
                )
                raw_rows.append(row)

    seen_keys: set[tuple[Any, ...]] = set()
    for row in raw_rows:
        key = (
            row.run_id,
            row.position_id,
            row.algorithm,
            row.ordering_seed,
            row.training_seed,
            row.repeat,
        )
        if key in seen_keys:
            raise RuntimeError(f"Duplicate depth-budget row key: {key!r}.")
        seen_keys.add(key)

    if len(raw_rows) != expected_rows:
        raise RuntimeError(f"Row count mismatch: expected {expected_rows}, got {len(raw_rows)}.")

    with raw_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(DEPTH_BUDGET_FIELDNAMES))
        writer.writeheader()
        for row in raw_rows:
            writer.writerow(row.to_dict())

    summaries = _summarize_depth_rows(raw_rows)
    if summaries:
        with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)

    metadata["status"] = "COMPLETED"
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["elapsed_wall_sec"] = round(time.perf_counter() - t_overall, 4)
    metadata["verification"] = {
        "expected_raw_rows": expected_rows,
        "actual_raw_rows": len(raw_rows),
        "unique_keys_verified": True,
    }
    metadata["summary_by_algorithm"] = summaries
    metadata["outputs"]["achievable_depth_raw_bytes"] = raw_csv_path.stat().st_size
    metadata["outputs"]["achievable_depth_summary_bytes"] = summary_csv_path.stat().st_size

    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure achievable search depth under a unified cumulative time budget."
    )
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--max-positions", type=int, default=None)
    parser.add_argument("--budget-ms", type=float, default=DEFAULT_BUDGET_MS)
    parser.add_argument("--depth-cap", type=int, default=DEFAULT_DEPTH_CAP)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Kümülatif zaman bütçesi ulaşılabilir derinlik kıyaslamaları için CLI giriş noktası."""
    args = _build_arg_parser().parse_args(argv)
    is_full = args.mode == "full"

    dataset = args.dataset if args.dataset is not None else (
        DEFAULT_FULL_DATASET_RELPATH if is_full else DEFAULT_SMOKE_DATASET_RELPATH
    )
    max_positions = args.max_positions if args.max_positions is not None else (
        None if is_full else DEFAULT_SMOKE_MAX_POSITIONS
    )
    random_seeds = tuple(args.random_seeds) if args.random_seeds is not None else (
        DEFAULT_FULL_RANDOM_SEEDS if is_full else DEFAULT_SMOKE_RANDOM_SEEDS
    )
    repeats = args.repeats if args.repeats is not None else (
        DEFAULT_DEPTH_REPEATS_FULL if is_full else DEFAULT_DEPTH_REPEATS_SMOKE
    )
    output_dir = args.output_dir if args.output_dir is not None else (
        DEFAULT_FULL_OUTPUT_DIR if is_full else DEFAULT_SMOKE_OUTPUT_DIR
    )
    cli_cmd = (
        ["python", "-m", "src.experiments.depth_budget", *list(argv)]
        if argv is not None
        else ["python", "-m", "src.experiments.depth_budget", *sys.argv[1:]]
    )

    meta = run_achievable_depth_experiment(
        dataset_path=dataset,
        output_dir=output_dir,
        budget_ms=args.budget_ms,
        depth_cap=args.depth_cap,
        random_seeds=random_seeds,
        repeats=repeats,
        run_id=args.run_id,
        mode=args.mode,
        max_positions=max_positions,
        cli_command=cli_cmd,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
