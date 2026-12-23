"""Tekrarlanabilir çoklu-tohum GA eğitim çoğaltımı ve yakınsama günlüğü (Aşama 9, Adım 7).

YALNIZCA ``artifacts/member3_ga/dataset_8d_60_30_45.json`` içindeki özgün Aşama 8
eğitim ve doğrulama bölümlerini, belgelendirilmiş ``D2`` hiperparametreleriyle
kullanır. Eğitim veya model seçimi için asla ``ds.test`` ya da Aşama 9 ayrılmış
(held-out) test kümesini kullanmaz; tüm çıktıları yalnızca
``results/training/<run_id>/`` altına kaydeder.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src.experiments.positions import compute_file_sha256
from src.experiments.runner import (
    FROZEN_GA_TRAINING_SEED,
    FROZEN_GA_WEIGHTS_RELPATH,
    collect_environment_metadata,
    load_frozen_ga_weights,
)
from src.ga import (
    GAConfig,
    GAResult,
    PositionSpec,
    load_dataset,
    run_ga,
)

ORIGINAL_DATASET_RELPATH: Final[Path] = Path("artifacts") / "member3_ga" / "dataset_8d_60_30_45.json"
DEFAULT_TRAINING_OUTPUT_DIR: Final[Path] = Path("results") / "training"
DEFAULT_TRAINING_SEEDS: Final[tuple[int, ...]] = (
    101,
    202,
    303,
    404,
    505,
    606,
    707,
    808,
    909,
    1010,
)

GENERATION_HISTORY_FIELDNAMES: Final[tuple[str, ...]] = (
    "run_id",
    "training_seed",
    "generation",
    "best_fitness",
    "mean_fitness",
    "worst_fitness",
    "std_fitness",
    "best_mean_expanded_nodes",
    "mean_expanded_nodes",
    "best_so_far_fitness",
    "best_so_far_mean_expanded_nodes",
)

SEED_SUMMARY_FIELDNAMES: Final[tuple[str, ...]] = (
    "run_id",
    "training_seed",
    "elapsed_time_sec",
    "best_train_fitness",
    "best_train_mean_expanded",
    "best_train_mean_visited",
    "best_train_mean_evaluated",
    "default_val_mean_expanded",
    "evolved_val_mean_expanded",
    "val_reduction_percent",
    "improved_over_default",
    "fitness_cache_hits",
    "fitness_cache_misses",
    "actual_recursive_search_calls",
    "total_search_calls",
    "w_win",
    "w_block",
    "w_center",
    "w_three",
    "w_two",
    "w_opp_two",
    "w_gift_penalty",
    "exact_match_frozen_d2_seed101",
    "max_abs_diff_vs_frozen",
)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_d2_ga_config(seed: int = FROZEN_GA_TRAINING_SEED) -> GAConfig:
    """docs/genetic_algorithm.md içindeki belgelendirilmiş Aşama 8.D D2 GAConfig ayarlarını döndürür."""
    return GAConfig(
        population_size=20,
        generations=20,
        search_depth=3,
        crossover_rate=0.8,
        mutation_rate=0.25,
        mutation_scale=0.15,
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        use_visited_tiebreak=True,
        reference_algorithm="auto",
        verify_best_move_training=False,
        verify_best_move_final=True,
        seed=seed,
    )


def _make_default_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"ga_d2_multiseed_{stamp}"


def _relative_or_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def run_multi_seed_training_replication(
    *,
    output_dir: str | Path = DEFAULT_TRAINING_OUTPUT_DIR,
    run_id: str | None = None,
    seeds: Sequence[int] = DEFAULT_TRAINING_SEEDS,
    base_config: GAConfig | None = None,
    dataset_path: str | Path | None = None,
    train_positions_override: Sequence[PositionSpec] | None = None,
    val_positions_override: Sequence[PositionSpec] | None = None,
    frozen_weights_path: str | Path | None = None,
    cli_command: Sequence[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Özgün eğitim/doğrulama bölümleri üzerinde bağımsız GA eğitim tohumlarını çalıştırır ve tüm yakınsama günlüklerini kaydeder."""
    t_overall = time.perf_counter()
    if not seeds:
        raise ValueError("seeds must be non-empty.")
    valid_seeds = tuple(int(s) for s in seeds)
    if len(set(valid_seeds)) != len(valid_seeds):
        raise ValueError(f"Duplicate training seeds provided: {valid_seeds}.")

    repo_root = _default_repo_root()
    cfg_base = base_config if base_config is not None else build_d2_ga_config(seed=valid_seeds[0])

    ds_path = Path(dataset_path) if dataset_path is not None else repo_root / ORIGINAL_DATASET_RELPATH
    if train_positions_override is not None and val_positions_override is not None:
        train_positions = tuple(train_positions_override)
        val_positions = tuple(val_positions_override)
        ds_file_sha = compute_file_sha256(ds_path) if ds_path.exists() else None
        ds_seed = None
    else:
        ds = load_dataset(ds_path)
        train_positions = ds.train
        val_positions = ds.validation
        ds_file_sha = compute_file_sha256(ds_path)
        ds_seed = ds.dataset_seed

    # Herhangi bir 'test' bölümü pozisyonunun eğitim/doğrulama verisine girmesini kesin olarak engelle
    for label, split_items in (("train", train_positions), ("validation", val_positions)):
        for pos in split_items:
            if pos.split == "test":
                raise ValueError(f"Test split position {pos.position_id!r} forbidden in {label}.")

    weights_path = (
        Path(frozen_weights_path)
        if frozen_weights_path is not None
        else repo_root / FROZEN_GA_WEIGHTS_RELPATH
    )
    frozen_weights = load_frozen_ga_weights(weights_path, verify_documented_d2_seed101=True)
    frozen_vec = frozen_weights.to_vector()
    frozen_sha = compute_file_sha256(weights_path)

    resolved_run_id = run_id.strip() if run_id is not None and run_id.strip() else _make_default_run_id()
    run_dir = Path(output_dir) / resolved_run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing training directory: {run_dir}. Choose a new --run-id."
        )
    run_dir.mkdir(parents=True, exist_ok=False)

    gen_csv_path = run_dir / "generation_history.csv"
    summary_csv_path = run_dir / "seed_summaries.csv"
    weights_json_path = run_dir / "trained_weights.json"
    meta_path = run_dir / "metadata.json"

    started_utc = datetime.now(timezone.utc).isoformat()
    expected_gen_rows = len(valid_seeds) * (cfg_base.generations + 1)

    metadata: dict[str, Any] = {
        "run_id": resolved_run_id,
        "status": "IN_PROGRESS",
        "started_utc": started_utc,
        "finished_utc": None,
        "command": list(cli_command) if cli_command is not None else list(sys.argv),
        "environment": collect_environment_metadata(repo_root),
        "training_dataset": {
            "path": _relative_or_posix(ds_path, repo_root),
            "dataset_seed": ds_seed,
            "train_positions_used": len(train_positions),
            "val_positions_used": len(val_positions),
            "test_positions_used": 0,
            "file_sha256": ds_file_sha,
        },
        "frozen_reference_weights": {
            "path": _relative_or_posix(weights_path, repo_root),
            "training_seed": FROZEN_GA_TRAINING_SEED,
            "weights_vector": list(frozen_vec),
            "file_sha256": frozen_sha,
        },
        "ga_config": cfg_base.to_dict(),
        "seeds": list(valid_seeds),
        "seed_101_reproducibility": None,
        "verification": {
            "expected_generation_rows": expected_gen_rows,
            "actual_generation_rows": 0,
            "expected_seed_rows": len(valid_seeds),
            "actual_seed_rows": 0,
        },
        "outputs": {
            "generation_history_csv": _relative_or_posix(gen_csv_path, repo_root),
            "seed_summaries_csv": _relative_or_posix(summary_csv_path, repo_root),
            "trained_weights_json": _relative_or_posix(weights_json_path, repo_root),
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    generation_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    trained_weights_payload: dict[str, Any] = {
        "run_id": resolved_run_id,
        "base_config": cfg_base.to_dict(),
        "frozen_reference_seed": FROZEN_GA_TRAINING_SEED,
        "frozen_reference_vector": list(frozen_vec),
        "models_by_seed": {},
    }
    seed_101_check: dict[str, Any] | None = None

    for idx, seed in enumerate(valid_seeds, start=1):
        seed_cfg = replace(cfg_base, seed=seed)
        if verbose:
            print(f"[{idx}/{len(valid_seeds)}] Running GA D2 training for seed={seed}...", flush=True)
        res: GAResult = run_ga(
            seed_cfg,
            train_positions=train_positions,
            val_positions=val_positions,
        )
        assert res.validation_comparison is not None
        vc = res.validation_comparison
        w_vec = res.best_weights.to_vector()
        max_abs_diff = max(abs(a - b) for a, b in zip(w_vec, frozen_vec))
        exact_match = w_vec == frozen_vec

        # Tohum 101 için üretilen ağırlıkların dondurulmuş D2 referans vektörüyle birebir eşleştiğini kaydet
        if seed == FROZEN_GA_TRAINING_SEED:
            seed_101_check = {
                "seed": seed,
                "exact_match_frozen_d2_seed101": exact_match,
                "max_abs_diff": max_abs_diff,
                "reproduced_vector": list(w_vec),
                "frozen_vector": list(frozen_vec),
                "elapsed_time_sec": round(res.elapsed_time_sec, 4),
            }

        for g in res.history:
            generation_rows.append(
                {
                    "run_id": resolved_run_id,
                    "training_seed": seed,
                    "generation": g.generation,
                    "best_fitness": g.best_fitness,
                    "mean_fitness": g.mean_fitness,
                    "worst_fitness": g.worst_fitness,
                    "std_fitness": g.std_fitness,
                    "best_mean_expanded_nodes": g.best_mean_expanded_nodes,
                    "mean_expanded_nodes": g.mean_expanded_nodes,
                    "best_so_far_fitness": g.best_so_far_fitness,
                    "best_so_far_mean_expanded_nodes": g.best_so_far_mean_expanded_nodes,
                }
            )

        seed_rows.append(
            {
                "run_id": resolved_run_id,
                "training_seed": seed,
                "elapsed_time_sec": round(res.elapsed_time_sec, 4),
                "best_train_fitness": res.best_train_evaluation.fitness,
                "best_train_mean_expanded": res.best_train_evaluation.mean_expanded_nodes,
                "best_train_mean_visited": res.best_train_evaluation.mean_visited_nodes,
                "best_train_mean_evaluated": res.best_train_evaluation.mean_evaluated_nodes,
                "default_val_mean_expanded": vc.default_evaluation.mean_expanded_nodes,
                "evolved_val_mean_expanded": vc.evolved_evaluation.mean_expanded_nodes,
                "val_reduction_percent": round(vc.reduction_percent, 6),
                "improved_over_default": vc.improved_over_default,
                "fitness_cache_hits": res.evaluator_stats.fitness_cache_hits,
                "fitness_cache_misses": res.evaluator_stats.fitness_cache_misses,
                "actual_recursive_search_calls": res.evaluator_stats.actual_recursive_search_calls,
                "total_search_calls": res.evaluator_stats.total_search_calls,
                "w_win": w_vec[0],
                "w_block": w_vec[1],
                "w_center": w_vec[2],
                "w_three": w_vec[3],
                "w_two": w_vec[4],
                "w_opp_two": w_vec[5],
                "w_gift_penalty": w_vec[6],
                "exact_match_frozen_d2_seed101": exact_match,
                "max_abs_diff_vs_frozen": max_abs_diff,
            }
        )

        trained_weights_payload["models_by_seed"][str(seed)] = {
            "training_seed": seed,
            "elapsed_time_sec": round(res.elapsed_time_sec, 4),
            "weights_vector": list(w_vec),
            "weights_named": asdict(res.best_weights),
            "best_train_mean_expanded": res.best_train_evaluation.mean_expanded_nodes,
            "val_reduction_percent": round(vc.reduction_percent, 6),
            "exact_match_frozen_d2_seed101": exact_match,
            "max_abs_diff_vs_frozen": max_abs_diff,
        }

        if verbose:
            print(
                f"  -> seed={seed} finished in {res.elapsed_time_sec:.2f}s | "
                f"train_exp={res.best_train_evaluation.mean_expanded_nodes:.4f} | "
                f"val_red={vc.reduction_percent:+.2f}% | "
                f"exact_frozen_match={exact_match}",
                flush=True,
            )

        # Her tohumdan sonra diske kademeli olarak yaz; böylece kısmi ilerleme güvenle korunur
        with gen_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(GENERATION_HISTORY_FIELDNAMES))
            writer.writeheader()
            writer.writerows(generation_rows)

        with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(SEED_SUMMARY_FIELDNAMES))
            writer.writeheader()
            writer.writerows(seed_rows)

        weights_json_path.write_text(
            json.dumps(trained_weights_payload, indent=2) + "\n", encoding="utf-8"
        )

    if len(generation_rows) != expected_gen_rows:
        raise RuntimeError(
            f"Generation history row mismatch: expected {expected_gen_rows}, got {len(generation_rows)}."
        )
    if len(seed_rows) != len(valid_seeds):
        raise RuntimeError(
            f"Seed summary row mismatch: expected {len(valid_seeds)}, got {len(seed_rows)}."
        )

    metadata["status"] = "COMPLETED"
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["elapsed_wall_sec"] = round(time.perf_counter() - t_overall, 4)
    metadata["seed_101_reproducibility"] = seed_101_check
    metadata["verification"] = {
        "expected_generation_rows": expected_gen_rows,
        "actual_generation_rows": len(generation_rows),
        "expected_seed_rows": len(valid_seeds),
        "actual_seed_rows": len(seed_rows),
    }
    metadata["outputs"]["generation_history_bytes"] = gen_csv_path.stat().st_size
    metadata["outputs"]["seed_summaries_bytes"] = summary_csv_path.stat().st_size
    metadata["outputs"]["trained_weights_bytes"] = weights_json_path.stat().st_size

    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replicate Stage 8 D2 multi-seed GA training on original train/val splits."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_TRAINING_SEEDS),
        help="Training seeds to run (default: 101 202 ... 1010).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_TRAINING_OUTPUT_DIR,
        help="Output directory under results/training.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Unique run directory name (must not already exist).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-seed progress prints.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Çoklu-tohum D2 GA eğitimini çoğaltmak ve yakınsama verilerini kaydetmek için CLI giriş noktası."""
    args = _build_arg_parser().parse_args(argv)
    cli_cmd = (
        ["python", "-m", "src.experiments.training", *list(argv)]
        if argv is not None
        else ["python", "-m", "src.experiments.training", *sys.argv[1:]]
    )
    meta = run_multi_seed_training_replication(
        output_dir=args.output_dir,
        run_id=args.run_id,
        seeds=tuple(args.seeds),
        cli_command=cli_cmd,
        verbose=not args.quiet,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
