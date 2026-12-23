"""Aşama 8.A, 8.B, 8.C ve 8.D için pilot deney yardımcı araçları."""

from __future__ import annotations

import gc
import json
import math
import statistics
import time
from collections.abc import Sequence, Set as AbstractSet
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.game import PLAYER_1, PLAYER_2, ConnectFourGame
from src.search import (
    DEFAULT_WEIGHTS,
    MoveOrderingWeights,
    alphabeta_search,
    create_weighted_orderer,
)

from .chromosome import Chromosome, _validate_positive_int, build_gene_bounds
from .fitness import FitnessEvaluator
from .genetic_algorithm import (
    GAConfig,
    GenerationStats,
    MultiSeedGAResult,
    _assert_no_test_positions,
    _mean_and_std,
    load_weights,
    run_ga,
    run_multi_seed_ga,
    save_weights,
)
from .positions import (
    DEFAULT_PHASE_RANGES,
    CanonicalKey,
    DatasetStats,
    PositionDataset,
    PositionSpec,
    canonical_board_key,
    generate_dataset,
    load_dataset,
    save_dataset,
)


def has_full_tactical_and_phase_coverage(dataset: PositionDataset) -> bool:
    """Boş olmayan her veri bölümü tüm 3 oyun evresini, her iki oyuncuyu ve tüm 3 taktik motifi kapsıyorsa True döndürür."""
    stats = dataset.summarize()
    for split_stats in (stats.train, stats.validation, stats.test):
        if split_stats.total_positions == 0:
            continue
        if any(count == 0 for count in split_stats.phase_counts.values()):
            return False
        if split_stats.player_counts[PLAYER_1] == 0 or split_stats.player_counts[PLAYER_2] == 0:
            return False
        if any(count == 0 for count in split_stats.tactical_counts.values()):
            return False
    return True


def find_tactically_diverse_dataset(
    train_size: int,
    val_size: int,
    test_size: int,
    *,
    start_seed: int = 42,
    max_seed_scans: int = 100,
    tactical_bias: float = 0.5,
    max_attempts_per_dataset: int = 5000,
    generation_policy: str = "heuristic_random",
    excluded_canonical_keys: AbstractSet[CanonicalKey] | None = None,
) -> PositionDataset:
    """Tüm veri bölümleri tam taktik, evre ve oyuncu çeşitliliğine ulaşana kadar deterministik veri seti tohumlarını tarar."""
    valid_scans = _validate_positive_int(max_seed_scans, "max_seed_scans")
    if isinstance(start_seed, bool) or not isinstance(start_seed, int):
        raise ValueError(f"start_seed must be a strict int, got {start_seed!r}.")

    for offset in range(valid_scans):
        candidate_seed = start_seed + offset
        ds = generate_dataset(
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            dataset_seed=candidate_seed,
            phase_ranges=DEFAULT_PHASE_RANGES,
            tactical_bias=tactical_bias,
            max_attempts=max_attempts_per_dataset,
            generation_policy=generation_policy,
            excluded_canonical_keys=excluded_canonical_keys,
        )
        if has_full_tactical_and_phase_coverage(ds):
            return ds

    raise RuntimeError(
        f"No dataset achieved full tactical, phase, and player diversity across "
        f"{valid_scans} seeds starting from {start_seed} for sizes {(train_size, val_size, test_size)}."
    )


def _evaluate_weights_metrics_with_median_time(
    positions: Sequence[PositionSpec | ConnectFourGame],
    depth: int,
    weights: MoveOrderingWeights,
    timing_repeats: int = 3,
) -> dict[str, Any]:
    """Verilen ağırlıklar için pozisyonlar üzerindeki arama düğüm metriklerini ve medyan gerçek çalışma süresini ölçer."""
    valid_depth = _validate_positive_int(depth, "depth")
    valid_repeats = _validate_positive_int(timing_repeats, "timing_repeats")
    _assert_no_test_positions(positions, "positions")

    orderer = create_weighted_orderer(weights)
    games = [p.to_game() if isinstance(p, PositionSpec) else p.clone() for p in positions]

    expanded_list: list[int] = []
    visited_list: list[int] = []
    evaluated_list: list[int] = []
    cutoffs_list: list[int] = []
    run_totals_sec: list[float] = []

    # Arama düğüm sayıları deterministik olduğundan ilk geçişte kaydedilir; süre ölçümü tüm tekrarlarda alınır.
    for rep in range(valid_repeats):
        rep_start = time.perf_counter()
        for g in games:
            res = alphabeta_search(g.clone(), depth=valid_depth, move_orderer=orderer)
            if rep == 0:
                expanded_list.append(res.stats.visited_nodes - res.stats.evaluated_nodes)
                visited_list.append(res.stats.visited_nodes)
                evaluated_list.append(res.stats.evaluated_nodes)
                cutoffs_list.append(res.stats.cutoffs)
        run_totals_sec.append(time.perf_counter() - rep_start)

    n = len(games)
    mean_exp = sum(expanded_list) / n
    std_exp = math.sqrt(sum((x - mean_exp) ** 2 for x in expanded_list) / n)
    median_total_sec = statistics.median(run_totals_sec)

    return {
        "depth": valid_depth,
        "num_positions": n,
        "timing_repeats": valid_repeats,
        "mean_expanded_nodes": round(mean_exp, 4),
        "std_expanded_nodes": round(std_exp, 4),
        "mean_visited_nodes": round(sum(visited_list) / n, 4),
        "mean_evaluated_nodes": round(sum(evaluated_list) / n, 4),
        "mean_cutoffs": round(sum(cutoffs_list) / n, 4),
        "median_total_time_sec": round(median_total_sec, 6),
        "median_time_per_position_ms": round((median_total_sec / n) * 1000.0, 4),
    }


def measure_single_eval_cost(
    positions: Sequence[PositionSpec | ConnectFourGame],
    depths: Sequence[int] = (3, 4, 5),
    weights: MoveOrderingWeights = DEFAULT_WEIGHTS,
    timing_repeats: int = 3,
) -> list[dict[str, Any]]:
    """Tek bir ağırlık vektörünü değerlendirmenin derinlik bazında arama maliyetini ölçer (yalnızca Train/Validation)."""
    _assert_no_test_positions(positions, "positions")
    return [
        _evaluate_weights_metrics_with_median_time(
            positions=positions,
            depth=d,
            weights=weights,
            timing_repeats=timing_repeats,
        )
        for d in depths
    ]


def run_timing_pilot_at_depth(
    train_positions: Sequence[PositionSpec | ConnectFourGame],
    val_positions: Sequence[PositionSpec | ConnectFourGame],
    depth: int,
    *,
    population_size: int = 10,
    generations: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Tek bir derinlikte küçük bir pilot GA çalıştırır ve aynı derinlikteki göreli iyileşme ile maliyeti raporlar."""
    _assert_no_test_positions(train_positions, "train_positions")
    _assert_no_test_positions(val_positions, "val_positions")
    valid_depth = _validate_positive_int(depth, "depth")

    cfg = GAConfig(
        population_size=population_size,
        generations=generations,
        search_depth=valid_depth,
        tournament_size=min(3, population_size),
        elitism_count=min(2, max(1, population_size // 5)),
        verify_best_move_training=False,
        verify_best_move_final=True,
        seed=seed,
    )
    res = run_ga(cfg, train_positions=train_positions, val_positions=val_positions)
    assert res.validation_comparison is not None
    vc = res.validation_comparison

    return {
        "depth": valid_depth,
        "population_size": cfg.population_size,
        "generations": cfg.generations,
        "seed": seed,
        "elapsed_time_sec": round(res.elapsed_time_sec, 4),
        "best_weights": list(res.best_weights.to_vector()),
        "train_best_mean_expanded_nodes": round(res.best_train_evaluation.mean_expanded_nodes, 4),
        "validation_default_mean_expanded_nodes": round(vc.default_evaluation.mean_expanded_nodes, 4),
        "validation_evolved_mean_expanded_nodes": round(vc.evolved_evaluation.mean_expanded_nodes, 4),
        "same_depth_reduction_nodes": round(vc.expanded_nodes_reduction, 4),
        "same_depth_reduction_percent": round(vc.reduction_percent, 4),
        "improved_over_default": vc.improved_over_default,
        "evaluator_stats": asdict(res.evaluator_stats),
    }


def _dataset_stats_to_dict(stats: DatasetStats) -> dict[str, Any]:
    return {
        "total_positions": stats.total_positions,
        "train": asdict(stats.train),
        "validation": asdict(stats.validation),
        "test": asdict(stats.test),
    }


def study_dataset_sizes(
    size_configs: Sequence[tuple[int, int, int]] = ((18, 12, 18), (30, 15, 30), (36, 18, 36)),
    *,
    search_depth: int = 3,
    start_seed: int = 42,
    tactical_bias: float = 0.5,
    timing_repeats: int = 3,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int, int], PositionDataset]]:
    """Yalnızca Train ve Validation metriklerini kullanarak veri seti boyutlarını inceler (Test bölümü ayrı tutulur)."""
    results: list[dict[str, Any]] = []
    datasets: dict[tuple[int, int, int], PositionDataset] = {}

    for train_n, val_n, test_n in size_configs:
        ds = find_tactically_diverse_dataset(
            train_size=train_n,
            val_size=val_n,
            test_size=test_n,
            start_seed=start_seed,
            tactical_bias=tactical_bias,
        )
        datasets[(train_n, val_n, test_n)] = ds
        train_metrics = _evaluate_weights_metrics_with_median_time(
            ds.train, depth=search_depth, weights=DEFAULT_WEIGHTS, timing_repeats=timing_repeats
        )
        val_metrics = _evaluate_weights_metrics_with_median_time(
            ds.validation, depth=search_depth, weights=DEFAULT_WEIGHTS, timing_repeats=timing_repeats
        )
        results.append(
            {
                "split_sizes": {"train": train_n, "validation": val_n, "test": test_n},
                "total_positions": train_n + val_n + test_n,
                "dataset_seed": ds.dataset_seed,
                "tactical_bias": ds.tactical_bias,
                "full_tactical_and_phase_coverage": has_full_tactical_and_phase_coverage(ds),
                "structural_stats": _dataset_stats_to_dict(ds.summarize()),
                "default_weights_train_metrics": train_metrics,
                "default_weights_validation_metrics": val_metrics,
            }
        )

    return results, datasets


def run_step_8a_pilot(
    output_dir: str | Path,
    *,
    size_configs: Sequence[tuple[int, int, int]] = ((18, 12, 18), (30, 15, 30), (36, 18, 36)),
    candidate_size: tuple[int, int, int] = (30, 15, 30),
    start_seed: int = 42,
    tactical_bias: float = 0.5,
    timing_repeats: int = 3,
) -> dict[str, Any]:
    """Adım 8.A'yı yürütür: veri seti çeşitlilik/boyut incelemesi ve derinlik bazlı süre maliyeti kıyaslaması."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    size_study, datasets = study_dataset_sizes(
        size_configs=size_configs,
        search_depth=3,
        start_seed=start_seed,
        tactical_bias=tactical_bias,
        timing_repeats=timing_repeats,
    )

    if candidate_size in datasets:
        candidate_ds = datasets[candidate_size]
    else:
        candidate_ds = find_tactically_diverse_dataset(
            train_size=candidate_size[0],
            val_size=candidate_size[1],
            test_size=candidate_size[2],
            start_seed=start_seed,
            tactical_bias=tactical_bias,
        )

    dataset_file = save_dataset(candidate_ds, out_path / "ga_dataset_candidate.json")

    single_eval_train_costs = measure_single_eval_cost(
        candidate_ds.train, depths=(3, 4, 5), weights=DEFAULT_WEIGHTS, timing_repeats=timing_repeats
    )
    single_eval_val_costs = measure_single_eval_cost(
        candidate_ds.validation, depths=(3, 4, 5), weights=DEFAULT_WEIGHTS, timing_repeats=timing_repeats
    )

    # Derinlik 3 ve 4 için küçük ölçekli pilot GA koşularıyla aynı derinlikteki iyileşme ve süre maliyeti ölçülür.
    pilot_depth3 = run_timing_pilot_at_depth(
        candidate_ds.train,
        candidate_ds.validation,
        depth=3,
        population_size=10,
        generations=5,
        seed=42,
    )
    pilot_depth4 = run_timing_pilot_at_depth(
        candidate_ds.train,
        candidate_ds.validation,
        depth=4,
        population_size=10,
        generations=5,
        seed=42,
    )

    report: dict[str, Any] = {
        "step": "8.A",
        "candidate_dataset_file": str(dataset_file),
        "candidate_split_sizes": {
            "train": len(candidate_ds.train),
            "validation": len(candidate_ds.validation),
            "test": len(candidate_ds.test),
        },
        "candidate_dataset_seed": candidate_ds.dataset_seed,
        "dataset_size_study_train_and_val_only": size_study,
        "single_eval_costs_default_weights_train": single_eval_train_costs,
        "single_eval_costs_default_weights_validation": single_eval_val_costs,
        "timing_pilot_runs_same_depth_comparison": {
            "depth_3": pilot_depth3,
            "depth_4": pilot_depth4,
        },
    }

    report_path = out_path / "step_8a_timing_and_dataset_study.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _serialize_history(history: Sequence[GenerationStats]) -> list[dict[str, Any]]:
    return [
        {
            "generation": g.generation,
            "best_fitness": round(g.best_fitness, 6),
            "mean_fitness": round(g.mean_fitness, 6),
            "worst_fitness": round(g.worst_fitness, 6),
            "std_fitness": round(g.std_fitness, 6),
            "best_mean_expanded_nodes": round(g.best_mean_expanded_nodes, 4),
            "mean_expanded_nodes": round(g.mean_expanded_nodes, 4),
            "best_so_far_fitness": round(g.best_so_far_fitness, 6),
            "best_so_far_mean_expanded_nodes": round(g.best_so_far_mean_expanded_nodes, 4),
        }
        for g in history
    ]


def run_tuning_experiment(
    label: str,
    config: GAConfig,
    seeds: Sequence[int],
    train_positions: Sequence[PositionSpec | ConnectFourGame],
    val_positions: Sequence[PositionSpec | ConnectFourGame],
    *,
    note: str = "",
) -> tuple[dict[str, Any], MultiSeedGAResult]:
    """Yalnızca Train + Validation üzerinde çoklu tohumlu bir hiperparametre ayar yapılandırması çalıştırır ve istatistikleri özetler."""
    _assert_no_test_positions(train_positions, "train_positions")
    _assert_no_test_positions(val_positions, "val_positions")

    ms_res = run_multi_seed_ga(
        base_config=config,
        seeds=seeds,
        train_positions=train_positions,
        val_positions=val_positions,
    )

    default_val = ms_res.default_validation_evaluation.mean_expanded_nodes
    per_seed_records: list[dict[str, Any]] = []
    reductions_nodes: list[float] = []
    reductions_pct: list[float] = []
    elapsed_list: list[float] = []
    total_recursive_calls = 0

    for run in ms_res.runs:
        assert run.validation_comparison is not None
        vc = run.validation_comparison
        reductions_nodes.append(vc.expanded_nodes_reduction)
        reductions_pct.append(vc.reduction_percent)
        elapsed_list.append(run.elapsed_time_sec)
        total_recursive_calls += run.evaluator_stats.actual_recursive_search_calls

        per_seed_records.append(
            {
                "seed": run.seed,
                "best_weights": list(run.best_weights.to_vector()),
                "train_best_mean_expanded_nodes": round(run.best_train_evaluation.mean_expanded_nodes, 4),
                "val_mean_expanded_nodes": round(vc.evolved_evaluation.mean_expanded_nodes, 4),
                "reduction_nodes": round(vc.expanded_nodes_reduction, 4),
                "reduction_percent": round(vc.reduction_percent, 4),
                "improved_over_default": vc.improved_over_default,
                "elapsed_time_sec": round(run.elapsed_time_sec, 4),
                "actual_recursive_search_calls": run.evaluator_stats.actual_recursive_search_calls,
                "history": _serialize_history(run.history),
            }
        )

    best_seed_rec = min(per_seed_records, key=lambda r: r["val_mean_expanded_nodes"])
    worst_seed_rec = max(per_seed_records, key=lambda r: r["val_mean_expanded_nodes"])
    mean_red_nodes, std_red_nodes = _mean_and_std(reductions_nodes)
    mean_red_pct, std_red_pct = _mean_and_std(reductions_pct)
    mean_elapsed, _ = _mean_and_std(elapsed_list)

    summary = {
        "label": label,
        "note": note,
        "config": {
            "population_size": config.population_size,
            "generations": config.generations,
            "search_depth": config.search_depth,
            "crossover_rate": config.crossover_rate,
            "mutation_rate": config.mutation_rate,
            "mutation_scale": (
                list(config.mutation_scale)
                if isinstance(config.mutation_scale, tuple)
                else config.mutation_scale
            ),
            "tournament_size": config.tournament_size,
            "elitism_count": config.elitism_count,
            "derived_ratio": config.derived_ratio,
            "perturbation_scale": config.perturbation_scale,
            "verify_best_move_training": config.verify_best_move_training,
            "verify_best_move_final": config.verify_best_move_final,
        },
        "seeds": list(ms_res.seeds),
        "default_val_mean_expanded_nodes": round(default_val, 4),
        "val_expanded_mean": round(ms_res.val_expanded_mean, 4),
        "val_expanded_std": round(ms_res.val_expanded_std, 4),
        "mean_reduction_nodes": round(mean_red_nodes, 4),
        "std_reduction_nodes": round(std_red_nodes, 4),
        "mean_reduction_percent": round(mean_red_pct, 4),
        "std_reduction_percent": round(std_red_pct, 4),
        "best_seed": best_seed_rec["seed"],
        "best_val_expanded_nodes": best_seed_rec["val_mean_expanded_nodes"],
        "best_reduction_nodes": best_seed_rec["reduction_nodes"],
        "best_reduction_percent": best_seed_rec["reduction_percent"],
        "worst_seed": worst_seed_rec["seed"],
        "worst_val_expanded_nodes": worst_seed_rec["val_mean_expanded_nodes"],
        "worst_reduction_nodes": worst_seed_rec["reduction_nodes"],
        "worst_reduction_percent": worst_seed_rec["reduction_percent"],
        "mean_elapsed_sec": round(mean_elapsed, 4),
        "total_elapsed_sec": round(ms_res.elapsed_time_sec, 4),
        "total_actual_recursive_search_calls": total_recursive_calls,
        "selected_weights": list(ms_res.selected_weights.to_vector()),
        "per_seed": per_seed_records,
    }
    return summary, ms_res


def select_best_tuning_entry(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """En iyi ayar kaydını önce Validation genişletilen düğüm azalmasına, ardından kararlılığa ve çalışma süresine göre seçer."""
    if not entries:
        raise ValueError("entries must be non-empty.")
    return min(
        entries,
        key=lambda e: (
            e["val_expanded_mean"],
            e["val_expanded_std"],
            e.get("mean_elapsed_sec", e.get("total_elapsed_sec", 0.0)),
        ),
    )


def evaluate_cross_depth_seeds(
    label: str,
    source_ms_result: MultiSeedGAResult,
    val_positions: Sequence[PositionSpec | ConnectFourGame],
    *,
    target_depth: int = 4,
    note: str = "",
) -> dict[str, Any]:
    """Bir MultiSeedGAResult içindeki tüm 3 tohumun evrimleşmiş ağırlıklarını target_depth derinliğinde Validation üzerinde yeniden değerlendirir."""
    _assert_no_test_positions(val_positions, "val_positions")
    valid_depth = _validate_positive_int(target_depth, "target_depth")

    eval_start = time.perf_counter()
    evaluator = FitnessEvaluator(
        reference_algorithm=source_ms_result.base_config.reference_algorithm,
        verify_best_move=True,
    )
    default_chrom = Chromosome.from_weights(DEFAULT_WEIGHTS, bounds=source_ms_result.base_config.bounds)
    default_eval = evaluator.evaluate(default_chrom, val_positions, depth=valid_depth, verify_best_move=True)

    per_seed_records: list[dict[str, Any]] = []
    expanded_vals: list[float] = []
    red_nodes_list: list[float] = []
    red_pct_list: list[float] = []

    for run in source_ms_result.runs:
        ev = evaluator.evaluate(run.best_chromosome, val_positions, depth=valid_depth, verify_best_move=True)
        red_nodes = default_eval.mean_expanded_nodes - ev.mean_expanded_nodes
        red_pct = (red_nodes / default_eval.mean_expanded_nodes) * 100.0 if default_eval.mean_expanded_nodes > 0 else 0.0
        expanded_vals.append(ev.mean_expanded_nodes)
        red_nodes_list.append(red_nodes)
        red_pct_list.append(red_pct)
        per_seed_records.append(
            {
                "seed": run.seed,
                "best_weights": list(run.best_weights.to_vector()),
                "val_mean_expanded_nodes": round(ev.mean_expanded_nodes, 4),
                "reduction_nodes": round(red_nodes, 4),
                "reduction_percent": round(red_pct, 4),
                "improved_over_default": ev.mean_expanded_nodes < default_eval.mean_expanded_nodes,
                "search_time_sec": round(ev.search_time_sec, 4),
            }
        )

    mean_exp, std_exp = _mean_and_std(expanded_vals)
    mean_red_nodes, std_red_nodes = _mean_and_std(red_nodes_list)
    mean_red_pct, std_red_pct = _mean_and_std(red_pct_list)
    best_rec = min(per_seed_records, key=lambda r: r["val_mean_expanded_nodes"])
    worst_rec = max(per_seed_records, key=lambda r: r["val_mean_expanded_nodes"])
    total_elapsed = time.perf_counter() - eval_start
    mean_elapsed = total_elapsed / len(per_seed_records)

    return {
        "label": label,
        "note": note,
        "source_search_depth": source_ms_result.base_config.search_depth,
        "target_eval_depth": valid_depth,
        "seeds": list(source_ms_result.seeds),
        "default_val_mean_expanded_nodes": round(default_eval.mean_expanded_nodes, 4),
        "val_expanded_mean": round(mean_exp, 4),
        "val_expanded_std": round(std_exp, 4),
        "mean_reduction_nodes": round(mean_red_nodes, 4),
        "std_reduction_nodes": round(std_red_nodes, 4),
        "mean_reduction_percent": round(mean_red_pct, 4),
        "std_reduction_percent": round(std_red_pct, 4),
        "best_seed": best_rec["seed"],
        "best_val_expanded_nodes": best_rec["val_mean_expanded_nodes"],
        "best_reduction_nodes": best_rec["reduction_nodes"],
        "best_reduction_percent": best_rec["reduction_percent"],
        "worst_seed": worst_rec["seed"],
        "worst_val_expanded_nodes": worst_rec["val_mean_expanded_nodes"],
        "worst_reduction_nodes": worst_rec["reduction_nodes"],
        "worst_reduction_percent": worst_rec["reduction_percent"],
        "mean_elapsed_sec": round(mean_elapsed, 4),
        "total_elapsed_sec": round(total_elapsed, 4),
        "evaluator_stats": asdict(evaluator.get_stats()),
        "per_seed": per_seed_records,
    }


def run_step_8b_tuning(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    seeds: Sequence[int] = (101, 202, 303),
) -> dict[str, Any]:
    """Adım 8.B aşamalı hiperparametre ayarını (T1-T7) yalnızca Train + Validation üzerinde yürütür."""
    dataset = load_dataset(dataset_path)
    dataset.verify_no_leakage()
    train_pos = dataset.train
    val_pos = dataset.validation

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    report_path = out_path / "step_8b_tuning_results.json"

    ms_results_by_label: dict[str, MultiSeedGAResult] = {}
    experiments: list[dict[str, Any]] = []

    # Uzun süren deneylerde ara ilerlemeyi kaybetmemek için her aşamadan sonra sonuçları diske yazar.
    def _flush_progress(status: str = "IN_PROGRESS", extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "step": "8.B",
            "status": status,
            "dataset_file": str(dataset_path),
            "dataset_seed": dataset.dataset_seed,
            "split_sizes_used": {
                "train": len(train_pos),
                "validation": len(val_pos),
                "test_untouched": len(dataset.test),
            },
            "seeds": list(seeds),
            "experiments": experiments,
        }
        if extra:
            payload.update(extra)
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    # T1: Mevcut başlangıç GAConfig varsayılanları (20x15, depth=3, mutation_rate=0.25, mutation_scale=0.10)
    t1_cfg = GAConfig(
        population_size=20,
        generations=15,
        search_depth=3,
        crossover_rate=0.8,
        mutation_rate=0.25,
        mutation_scale=0.10,
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )
    t1_summary, t1_ms = run_tuning_experiment(
        "T1",
        t1_cfg,
        seeds,
        train_pos,
        val_pos,
        note="Initial GAConfig defaults (20x15, depth=3, mutation_rate=0.25, mutation_scale=0.10).",
    )
    experiments.append(t1_summary)
    ms_results_by_label["T1"] = t1_ms
    _flush_progress()

    # T2: mutation_rate = 1/7 etkisini izole et
    t2_cfg = GAConfig(
        population_size=20,
        generations=15,
        search_depth=3,
        crossover_rate=0.8,
        mutation_rate=1.0 / 7.0,
        mutation_scale=0.10,
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )
    t2_summary, t2_ms = run_tuning_experiment(
        "T2",
        t2_cfg,
        seeds,
        train_pos,
        val_pos,
        note="Isolate mutation_rate=1/7 (~0.1429) vs 0.25 in T1.",
    )
    experiments.append(t2_summary)
    ms_results_by_label["T2"] = t2_ms
    _flush_progress()

    best_rate_entry = select_best_tuning_entry([t1_summary, t2_summary])
    best_mut_rate = float(best_rate_entry["config"]["mutation_rate"])

    # T3: T1/T2'den seçilen en iyi mutation_rate ile mutation_scale = 0.15 etkisini izole et
    t3_cfg = GAConfig(
        population_size=20,
        generations=15,
        search_depth=3,
        crossover_rate=0.8,
        mutation_rate=best_mut_rate,
        mutation_scale=0.15,
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )
    t3_summary, t3_ms = run_tuning_experiment(
        "T3",
        t3_cfg,
        seeds,
        train_pos,
        val_pos,
        note=f"Isolate mutation_scale=0.15 using best mutation_rate from {best_rate_entry['label']}.",
    )
    experiments.append(t3_summary)
    ms_results_by_label["T3"] = t3_ms
    _flush_progress()

    best_mut_entry = select_best_tuning_entry([t1_summary, t2_summary, t3_summary])
    best_mut_rate = float(best_mut_entry["config"]["mutation_rate"])
    best_mut_scale = float(best_mut_entry["config"]["mutation_scale"])

    # T4: Birleşik eğitim bütçesi artışı (30x30)
    t4_cfg = GAConfig(
        population_size=30,
        generations=30,
        search_depth=3,
        crossover_rate=0.8,
        mutation_rate=best_mut_rate,
        mutation_scale=best_mut_scale,
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )
    t4_summary, t4_ms = run_tuning_experiment(
        "T4",
        t4_cfg,
        seeds,
        train_pos,
        val_pos,
        note=(
            "Measures combined effect of increasing training budget (20x15 -> 30x30), "
            "not isolated independent effects of population_size and generations."
        ),
    )
    experiments.append(t4_summary)
    ms_results_by_label["T4"] = t4_ms
    _flush_progress()

    # T5: Temel belirtim bütçesi (30x50)
    t5_cfg = GAConfig(
        population_size=30,
        generations=50,
        search_depth=3,
        crossover_rate=0.8,
        mutation_rate=best_mut_rate,
        mutation_scale=best_mut_scale,
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )
    t5_summary, t5_ms = run_tuning_experiment(
        "T5",
        t5_cfg,
        seeds,
        train_pos,
        val_pos,
        note="Baseline-spec budget (30x50) using best mutation parameters from T1-T3.",
    )
    experiments.append(t5_summary)
    ms_results_by_label["T5"] = t5_ms
    _flush_progress()

    # Yalnızca T4/T5 arasından değil, tüm T1-T5 denemeleri arasından en iyisini seç
    best_d3_entry = select_best_tuning_entry([t1_summary, t2_summary, t3_summary, t4_summary, t5_summary])
    best_d3_label = str(best_d3_entry["label"])
    best_d3_ms = ms_results_by_label[best_d3_label]
    best_d3_cfg = best_d3_entry["config"]

    # T6: T1-T5 arasındaki en iyi yapılandırmayı doğrudan depth = 4'te eğit
    t6_cfg = GAConfig(
        population_size=int(best_d3_cfg["population_size"]),
        generations=int(best_d3_cfg["generations"]),
        search_depth=4,
        crossover_rate=0.8,
        mutation_rate=float(best_d3_cfg["mutation_rate"]),
        mutation_scale=float(best_d3_cfg["mutation_scale"]),
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )
    t6_summary, _ = run_tuning_experiment(
        "T6",
        t6_cfg,
        seeds,
        train_pos,
        val_pos,
        note=f"Direct depth=4 training using best configuration across T1-T5 ({best_d3_label}).",
    )
    experiments.append(t6_summary)
    _flush_progress()

    # T7: En iyi(T1-T5) denemesindeki tüm 3 tohumun evrimleşmiş ağırlıklarını depth = 4'te çapraz derinlik değerlendirmesine al
    t7_summary = evaluate_cross_depth_seeds(
        "T7",
        source_ms_result=best_d3_ms,
        val_positions=val_pos,
        target_depth=4,
        note=f"Cross-depth Validation at depth=4 for all 3 seeds' weights trained in {best_d3_label} (depth=3).",
    )
    experiments.append(t7_summary)

    # depth=4 düzeyinde T6 ve T7 sonuçlarını adil biçimde karşılaştır
    best_d4_winner = select_best_tuning_entry([t6_summary, t7_summary])

    return _flush_progress(
        status="COMPLETED",
        extra={
            "best_mutation_rate_from_T1_T2": best_rate_entry["label"],
            "best_mutation_from_T1_T3": best_mut_entry["label"],
            "best_depth3_config_across_T1_T5": best_d3_label,
            "best_depth4_comparison_T6_vs_T7": best_d4_winner["label"],
        },
    )


def _measure_clean_search_with_median_time(
    positions: Sequence[PositionSpec | ConnectFourGame],
    depth: int,
    weights: MoveOrderingWeights,
    timing_repeats: int,
) -> dict[str, Any]:
    """Tüm düğüm metriklerini ve medyan süreyi ölçmek için pozisyonlar üzerinde temiz alphabeta_search geçişleri çalıştırır."""
    valid_depth = _validate_positive_int(depth, "depth")
    valid_repeats = _validate_positive_int(timing_repeats, "timing_repeats")
    if not positions:
        raise ValueError("positions must be non-empty.")

    orderer = create_weighted_orderer(weights)
    games = [p.to_game() if isinstance(p, PositionSpec) else p.clone() for p in positions]

    expanded_list: list[int] = []
    visited_list: list[int] = []
    evaluated_list: list[int] = []
    cutoffs_list: list[int] = []
    pass_times_sec: list[float] = []

    for rep in range(valid_repeats):
        start = time.perf_counter()
        for g in games:
            res = alphabeta_search(g.clone(), depth=valid_depth, move_orderer=orderer)
            if rep == 0:
                expanded_list.append(res.stats.visited_nodes - res.stats.evaluated_nodes)
                visited_list.append(res.stats.visited_nodes)
                evaluated_list.append(res.stats.evaluated_nodes)
                cutoffs_list.append(res.stats.cutoffs)
        pass_times_sec.append(time.perf_counter() - start)

    n = len(games)
    total_exp = sum(expanded_list)
    total_vis = sum(visited_list)
    total_eval = sum(evaluated_list)
    total_cut = sum(cutoffs_list)
    median_sec = statistics.median(pass_times_sec)

    return {
        "depth": valid_depth,
        "num_positions": n,
        "timing_repeats": valid_repeats,
        "total_expanded_nodes": total_exp,
        "mean_expanded_nodes": round(total_exp / n, 4),
        "total_visited_nodes": total_vis,
        "mean_visited_nodes": round(total_vis / n, 4),
        "total_evaluated_nodes": total_eval,
        "mean_evaluated_nodes": round(total_eval / n, 4),
        "total_cutoffs": total_cut,
        "mean_cutoffs": round(total_cut / n, 4),
        "median_total_time_sec": round(median_sec, 6),
        "median_time_per_position_ms": round((median_sec / n) * 1000.0, 4),
        "pass_times_sec": [round(t, 6) for t in pass_times_sec],
    }


def _measure_interleaved_pair_median_time(
    positions: Sequence[PositionSpec | ConnectFourGame],
    depth: int,
    default_weights: MoveOrderingWeights,
    evolved_weights: MoveOrderingWeights,
    timing_repeats: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Düğüm metriklerini ve adil dönüşümlü medyan süre ölçümünü (ısınma geçişi + sırayla değişen A/B geçişleri) hesaplar."""
    valid_depth = _validate_positive_int(depth, "depth")
    valid_repeats = _validate_positive_int(timing_repeats, "timing_repeats")
    if not positions:
        raise ValueError("positions must be non-empty.")

    orderer_def = create_weighted_orderer(default_weights)
    orderer_ev = create_weighted_orderer(evolved_weights)
    games = [p.to_game() if isinstance(p, PositionSpec) else p.clone() for p in positions]
    n = len(games)

    # Her iki ağırlık kümesi için süresiz ısınma geçişi ve deterministik düğüm metriklerinin kaydı
    def _run_pass(orderer: Any, record_nodes: bool) -> tuple[float, list[int], list[int], list[int], list[int]]:
        exp_l: list[int] = []
        vis_l: list[int] = []
        eval_l: list[int] = []
        cut_l: list[int] = []
        start = time.perf_counter()
        for g in games:
            res = alphabeta_search(g.clone(), depth=valid_depth, move_orderer=orderer)
            if record_nodes:
                exp_l.append(res.stats.visited_nodes - res.stats.evaluated_nodes)
                vis_l.append(res.stats.visited_nodes)
                eval_l.append(res.stats.evaluated_nodes)
                cut_l.append(res.stats.cutoffs)
        return time.perf_counter() - start, exp_l, vis_l, eval_l, cut_l

    _, def_exp, def_vis, def_eval, def_cut = _run_pass(orderer_def, record_nodes=True)
    _, ev_exp, ev_vis, ev_eval, ev_cut = _run_pass(orderer_ev, record_nodes=True)

    # Önbellek ve sistem yükü yanlılığını azaltmak için her tekrarda çöp toplama yapılır ve A/B sırası değiştirilir.
    def_times: list[float] = []
    ev_times: list[float] = []
    for rep in range(valid_repeats):
        gc.collect()
        if rep % 2 == 0:
            t_def, *_ = _run_pass(orderer_def, record_nodes=False)
            t_ev, *_ = _run_pass(orderer_ev, record_nodes=False)
        else:
            t_ev, *_ = _run_pass(orderer_ev, record_nodes=False)
            t_def, *_ = _run_pass(orderer_def, record_nodes=False)
        def_times.append(t_def)
        ev_times.append(t_ev)

    def _pack(
        exp_l: list[int],
        vis_l: list[int],
        eval_l: list[int],
        cut_l: list[int],
        times: list[float],
    ) -> dict[str, Any]:
        total_exp = sum(exp_l)
        total_vis = sum(vis_l)
        total_eval = sum(eval_l)
        total_cut = sum(cut_l)
        median_sec = statistics.median(times)
        sorted_t = sorted(times)
        q1 = sorted_t[len(sorted_t) // 4]
        q3 = sorted_t[(3 * len(sorted_t)) // 4]
        return {
            "depth": valid_depth,
            "num_positions": n,
            "timing_repeats": valid_repeats,
            "timing_mode": "interleaved_warmup",
            "total_expanded_nodes": total_exp,
            "mean_expanded_nodes": round(total_exp / n, 4),
            "total_visited_nodes": total_vis,
            "mean_visited_nodes": round(total_vis / n, 4),
            "total_evaluated_nodes": total_eval,
            "mean_evaluated_nodes": round(total_eval / n, 4),
            "total_cutoffs": total_cut,
            "mean_cutoffs": round(total_cut / n, 4),
            "median_total_time_sec": round(median_sec, 6),
            "median_time_per_position_ms": round((median_sec / n) * 1000.0, 4),
            "iqr_total_time_sec": round(q3 - q1, 6),
            "pass_times_sec": [round(t, 6) for t in times],
        }

    return (
        _pack(def_exp, def_vis, def_eval, def_cut, def_times),
        _pack(ev_exp, ev_vis, ev_eval, ev_cut, ev_times),
    )


def evaluate_weights_comparison_on_positions(
    positions: Sequence[PositionSpec | ConnectFourGame],
    *,
    depths: Sequence[int] = (3, 4),
    evolved_weights: MoveOrderingWeights,
    default_weights: MoveOrderingWeights = DEFAULT_WEIGHTS,
    timing_repeats: int = 5,
    verify_best_move: bool = True,
) -> list[dict[str, Any]]:
    """Varsayılan ve evrimleşmiş ağırlıkları aynı derinliklerde tüm 6 metrik üzerinden karşılaştırır."""
    if not positions:
        raise ValueError("positions must be non-empty.")

    default_chrom = Chromosome.from_weights(default_weights)
    evolved_chrom = Chromosome.from_weights(evolved_weights)
    comparisons: list[dict[str, Any]] = []

    for depth in depths:
        valid_depth = _validate_positive_int(depth, "depth")
        evaluator = FitnessEvaluator(reference_algorithm="minimax", verify_best_move=verify_best_move)

        # Doğruluk kontrolü (Minimax değeri + verify_best_move)
        default_check = evaluator.evaluate(default_chrom, positions, depth=valid_depth, verify_best_move=verify_best_move)
        evolved_check = evaluator.evaluate(evolved_chrom, positions, depth=valid_depth, verify_best_move=verify_best_move)

        default_metrics, evolved_metrics = _measure_interleaved_pair_median_time(
            positions, valid_depth, default_weights, evolved_weights, timing_repeats
        )

        def _pct_change(base: float, new: float) -> float:
            if base == 0.0:
                return 0.0
            return round(((base - new) / base) * 100.0, 4)

        exp_red = default_metrics["mean_expanded_nodes"] - evolved_metrics["mean_expanded_nodes"]
        vis_red = default_metrics["mean_visited_nodes"] - evolved_metrics["mean_visited_nodes"]
        eval_red = default_metrics["mean_evaluated_nodes"] - evolved_metrics["mean_evaluated_nodes"]
        cut_diff = evolved_metrics["mean_cutoffs"] - default_metrics["mean_cutoffs"]
        time_diff_ms = (
            evolved_metrics["median_time_per_position_ms"] - default_metrics["median_time_per_position_ms"]
        )

        comparisons.append(
            {
                "depth": valid_depth,
                "num_positions": len(positions),
                "minimax_agreement_rate": 1.0,
                "verified_best_move": verify_best_move,
                "reference_algorithm": evolved_check.reference_algorithm,
                "default_weights_metrics": default_metrics,
                "evolved_weights_metrics": evolved_metrics,
                "comparison": {
                    "expanded_nodes_reduction_mean": round(exp_red, 4),
                    "expanded_nodes_reduction_percent": _pct_change(
                        default_metrics["mean_expanded_nodes"],
                        evolved_metrics["mean_expanded_nodes"],
                    ),
                    "visited_nodes_reduction_mean": round(vis_red, 4),
                    "visited_nodes_reduction_percent": _pct_change(
                        default_metrics["mean_visited_nodes"],
                        evolved_metrics["mean_visited_nodes"],
                    ),
                    "evaluated_nodes_reduction_mean": round(eval_red, 4),
                    "evaluated_nodes_reduction_percent": _pct_change(
                        default_metrics["mean_evaluated_nodes"],
                        evolved_metrics["mean_evaluated_nodes"],
                    ),
                    "cutoffs_change_mean": round(cut_diff, 4),
                    "median_time_diff_ms_per_pos": round(time_diff_ms, 4),
                    "evolved_faster_than_default": (
                        evolved_metrics["median_total_time_sec"] < default_metrics["median_total_time_sec"]
                    ),
                    "improved_expanded_nodes": (
                        evolved_metrics["mean_expanded_nodes"] < default_metrics["mean_expanded_nodes"]
                    ),
                    "default_verified": default_check.verified_best_move,
                    "evolved_verified": evolved_check.verified_best_move,
                },
            }
        )

    return comparisons


def replay_demo_log_comparison(
    demo_log_path: str | Path,
    evolved_weights: MoveOrderingWeights,
    default_weights: MoveOrderingWeights = DEFAULT_WEIGHTS,
    *,
    timing_repeats: int = 5,
) -> dict[str, Any]:
    """Kaydedilmiş demo_play pozisyonlarını DEFAULT_WEIGHTS ve evrimleşmiş ağırlıklarla (medyan süre) yeniden değerlendirir."""
    source = Path(demo_log_path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    sessions = raw.get("sessions", [])
    if not isinstance(sessions, list) or not sessions:
        raise ValueError(f"No sessions found in demo log: {source}")

    session_reports: list[dict[str, Any]] = []
    all_games_by_depth: dict[int, list[ConnectFourGame]] = {}

    for session in sessions:
        ai_turns = session.get("ai_turns", [])
        if not ai_turns:
            continue

        turn_games: list[ConnectFourGame] = []
        session_depth = int(session["search_depth"])
        recorded_scores: list[int] = []

        for turn in ai_turns:
            starter = int(turn["starting_player"])
            game = ConnectFourGame(starting_player=starter)
            for col in turn["moves_before_ai"]:
                game.make_move(int(col))
            if game.is_terminal():
                raise ValueError(f"Demo turn {turn.get('turn_index')} in {session['session_id']} is terminal.")
            turn_games.append(game)
            recorded_scores.append(int(turn["minimax_score"]))
            all_games_by_depth.setdefault(int(turn["depth"]), []).append(game)

        # Oturumun kendi search_depth derinliğinde karşılaştır
        comp = evaluate_weights_comparison_on_positions(
            turn_games,
            depths=(session_depth,),
            evolved_weights=evolved_weights,
            default_weights=default_weights,
            timing_repeats=timing_repeats,
            verify_best_move=True,
        )[0]

        # Minimax skorlarının orijinal demo günlüğü kayıtlarıyla uyumunu doğrula
        orderer_ev = create_weighted_orderer(evolved_weights)
        orderer_def = create_weighted_orderer(default_weights)
        for idx, g in enumerate(turn_games):
            res_def = alphabeta_search(g.clone(), depth=session_depth, move_orderer=orderer_def)
            res_ev = alphabeta_search(g.clone(), depth=session_depth, move_orderer=orderer_ev)
            if res_def.best_score != recorded_scores[idx] or res_ev.best_score != recorded_scores[idx]:
                raise RuntimeError(
                    f"Demo score mismatch in session {session['session_id']} turn {idx + 1}: "
                    f"recorded={recorded_scores[idx]}, def={res_def.best_score}, ev={res_ev.best_score}."
                )

        session_reports.append(
            {
                "session_id": session["session_id"],
                "status": session.get("status"),
                "depth": session_depth,
                "num_ai_turns": len(turn_games),
                "matches_recorded_minimax_scores": True,
                "evaluation": comp,
            }
        )

    overall_by_depth: list[dict[str, Any]] = []
    for depth_val, games in sorted(all_games_by_depth.items()):
        overall_by_depth.append(
            evaluate_weights_comparison_on_positions(
                games,
                depths=(depth_val,),
                evolved_weights=evolved_weights,
                default_weights=default_weights,
                timing_repeats=timing_repeats,
                verify_best_move=True,
            )[0]
        )

    return {
        "demo_log_file": str(source),
        "timing_repeats": timing_repeats,
        "num_sessions_evaluated": len(session_reports),
        "sessions": session_reports,
        "overall_by_depth": overall_by_depth,
    }


def generate_step_8c_plots(
    tuning_report: dict[str, Any],
    final_eval_report: dict[str, Any],
    output_dir: str | Path,
) -> list[str]:
    """Matplotlib kullanarak Adım 8.C ayar ilerleme ve test/demo karşılaştırma grafiklerini oluşturur."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []

    experiments = tuning_report.get("experiments", [])
    d3_exps = [e for e in experiments if e.get("config", {}).get("search_depth") == 3]
    d4_exps = [e for e in experiments if e["label"] in ("T6", "T7")]

    # Grafik 1: Hiperparametre Ayar İlerlemesi (Validation Ortalama Genişletilen Düğüm +- Std)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    if d3_exps:
        labels_3 = [e["label"] for e in d3_exps]
        means_3 = [e["val_expanded_mean"] for e in d3_exps]
        stds_3 = [e["val_expanded_std"] for e in d3_exps]
        default_3 = d3_exps[0]["default_val_mean_expanded_nodes"]

        axes[0].bar(labels_3, means_3, yerr=stds_3, capsize=5, color="#4C78A8", alpha=0.88, label="Evolved (Mean ± Std)")
        axes[0].axhline(default_3, color="#E45756", linestyle="--", linewidth=1.8, label=f"DEFAULT_WEIGHTS ({default_3:.2f})")
        axes[0].set_title("Validation Expanded Nodes (Depth = 3 Tuning)")
        axes[0].set_ylabel("Mean Expanded Nodes (Lower is Better)")
        axes[0].set_ylim(bottom=min(means_3) * 0.92, top=default_3 * 1.03)
        axes[0].legend()
        axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    if d4_exps:
        labels_4 = [f"{e['label']}\n({'Direct d=4' if e['label'] == 'T6' else 'From d=3'})" for e in d4_exps]
        means_4 = [e["val_expanded_mean"] for e in d4_exps]
        stds_4 = [e["val_expanded_std"] for e in d4_exps]
        default_4 = d4_exps[0]["default_val_mean_expanded_nodes"]

        axes[1].bar(labels_4, means_4, yerr=stds_4, capsize=5, color="#54A24B", alpha=0.88, label="Evolved (Mean ± Std)")
        axes[1].axhline(default_4, color="#E45756", linestyle="--", linewidth=1.8, label=f"DEFAULT_WEIGHTS ({default_4:.2f})")
        axes[1].set_title("Validation Expanded Nodes (Depth = 4: T6 vs T7)")
        axes[1].set_ylabel("Mean Expanded Nodes (Lower is Better)")
        axes[1].set_ylim(bottom=min(means_4) * 0.95, top=default_4 * 1.02)
        axes[1].legend()
        axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    tuning_plot_path = out_path / "ga_tuning_progression.png"
    fig.savefig(tuning_plot_path, dpi=150)
    plt.close(fig)
    generated_files.append(str(tuning_plot_path))

    # Grafik 2: Test (d=3, d=4) ve Demo (d=4) üzerinde DEFAULT_WEIGHTS ve Evrimleşmiş Ağırlıkların karşılaştırması
    test_comps = final_eval_report.get("test_evaluation", [])
    demo_overall = final_eval_report.get("demo_replay_evaluation", {}).get("overall_by_depth", [])

    group_labels: list[str] = []
    default_exp_pct: list[float] = []
    evolved_exp_pct: list[float] = []
    default_times: list[float] = []
    evolved_times: list[float] = []

    for item in test_comps:
        d = item["depth"]
        group_labels.append(f"Test (n={item['num_positions']}, d={d})")
        default_exp_pct.append(item["default_weights_metrics"]["mean_expanded_nodes"])
        evolved_exp_pct.append(item["evolved_weights_metrics"]["mean_expanded_nodes"])
        default_times.append(item["default_weights_metrics"]["median_time_per_position_ms"])
        evolved_times.append(item["evolved_weights_metrics"]["median_time_per_position_ms"])

    for item in demo_overall:
        d = item["depth"]
        group_labels.append(f"Demo Log (n={item['num_positions']}, d={d})")
        default_exp_pct.append(item["default_weights_metrics"]["mean_expanded_nodes"])
        evolved_exp_pct.append(item["evolved_weights_metrics"]["mean_expanded_nodes"])
        default_times.append(item["default_weights_metrics"]["median_time_per_position_ms"])
        evolved_times.append(item["evolved_weights_metrics"]["median_time_per_position_ms"])

    if group_labels:
        x = list(range(len(group_labels)))
        width = 0.35
        fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.8))

        axes2[0].bar([i - width / 2 for i in x], default_exp_pct, width, label="DEFAULT_WEIGHTS", color="#E45756")
        axes2[0].bar([i + width / 2 for i in x], evolved_exp_pct, width, label="Evolved Weights (T4)", color="#4C78A8")
        axes2[0].set_xticks(x)
        axes2[0].set_xticklabels(group_labels)
        axes2[0].set_ylabel("Mean Expanded Nodes")
        axes2[0].set_title("Expanded Nodes: DEFAULT vs Evolved (Lower is Better)")
        axes2[0].legend()
        axes2[0].grid(axis="y", linestyle=":", alpha=0.5)

        axes2[1].bar([i - width / 2 for i in x], default_times, width, label="DEFAULT_WEIGHTS", color="#E45756")
        axes2[1].bar([i + width / 2 for i in x], evolved_times, width, label="Evolved Weights (T4)", color="#4C78A8")
        axes2[1].set_xticks(x)
        axes2[1].set_xticklabels(group_labels)
        axes2[1].set_ylabel("Median Time per Position (ms)")
        axes2[1].set_title("Median Execution Time: DEFAULT vs Evolved")
        axes2[1].legend()
        axes2[1].grid(axis="y", linestyle=":", alpha=0.5)

        fig2.tight_layout()
        comp_plot_path = out_path / "ga_test_and_demo_comparison.png"
        fig2.savefig(comp_plot_path, dpi=150)
        plt.close(fig2)
        generated_files.append(str(comp_plot_path))

    return generated_files


def run_step_8c_final_evaluation(
    dataset_path: str | Path,
    tuning_results_path: str | Path,
    output_dir: str | Path,
    *,
    demo_log_path: str | Path | None = None,
    source_label: str = "T4",
    timing_repeats: int = 5,
) -> dict[str, Any]:
    """Yeniden eğitim yapmadan Validation ile seçilmiş kayıtlı ağırlıkları kullanarak Adım 8.C nihai değerlendirmesini çalıştırır."""
    dataset = load_dataset(dataset_path)
    dataset.verify_no_leakage()

    tuning_data = json.loads(Path(tuning_results_path).read_text(encoding="utf-8"))
    experiments = tuning_data.get("experiments", [])
    chosen_entry = next((e for e in experiments if e.get("label") == source_label), None)
    if chosen_entry is None:
        raise ValueError(f"Tuning entry {source_label!r} not found in {tuning_results_path}.")

    selected_weights = MoveOrderingWeights.from_vector(chosen_entry["selected_weights"])
    chosen_seed = int(chosen_entry["best_seed"])

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    weights_file = save_weights(selected_weights, out_path / "ga_best_weights.json")
    final_config_payload = {
        "selected_from_experiment": source_label,
        "selected_seed_from_validation": chosen_seed,
        "dataset_file": str(dataset_path),
        "dataset_seed": dataset.dataset_seed,
        "split_sizes": {
            "train": len(dataset.train),
            "validation": len(dataset.validation),
            "test": len(dataset.test),
        },
        "ga_config": chosen_entry["config"],
        "tuning_seeds": chosen_entry["seeds"],
        "selected_weights_vector": list(selected_weights.to_vector()),
    }
    config_file = out_path / "ga_final_config.json"
    config_file.write_text(json.dumps(final_config_payload, indent=2), encoding="utf-8")

    # Ayrı tutulan Test bölümü üzerinde derinlik 3 ve 4'te tek seferlik nihai değerlendirme
    test_eval = evaluate_weights_comparison_on_positions(
        dataset.test,
        depths=(3, 4),
        evolved_weights=selected_weights,
        default_weights=DEFAULT_WEIGHTS,
        timing_repeats=timing_repeats,
        verify_best_move=True,
    )

    demo_eval: dict[str, Any] | None = None
    if demo_log_path is not None and Path(demo_log_path).exists():
        demo_eval = replay_demo_log_comparison(
            demo_log_path,
            evolved_weights=selected_weights,
            default_weights=DEFAULT_WEIGHTS,
            timing_repeats=timing_repeats,
        )

    report: dict[str, Any] = {
        "step": "8.C",
        "selected_from_experiment": source_label,
        "selected_seed_from_validation": chosen_seed,
        "retrained": False,
        "weights_file": str(weights_file),
        "config_file": str(config_file),
        "selected_weights": list(selected_weights.to_vector()),
        "default_weights": list(DEFAULT_WEIGHTS.to_vector()),
        "timing_repeats": timing_repeats,
        "test_evaluation": test_eval,
        "demo_replay_evaluation": demo_eval or {},
    }

    plot_files = generate_step_8c_plots(tuning_data, report, out_path)
    report["plot_files"] = plot_files

    report_path = out_path / "step_8c_final_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def extract_canonical_keys_from_dataset(dataset: PositionDataset) -> set[CanonicalKey]:
    """Mevcut bir PositionDataset içindeki ayna simetrisine değişmez tüm kanonik tahta anahtarlarını çıkarır."""
    return {pos.canonical_key() for pos in dataset.all_positions()}


def extract_canonical_keys_from_demo_log(demo_log_path: str | Path) -> set[CanonicalKey]:
    """Bir demo_play JSON günlüğündeki ayna simetrisine değişmez tüm kanonik tahta anahtarlarını çıkarır."""
    source = Path(demo_log_path)
    if not source.exists():
        return set()
    raw = json.loads(source.read_text(encoding="utf-8"))
    keys: set[CanonicalKey] = set()
    for session in raw.get("sessions", []):
        for turn in session.get("ai_turns", []):
            game = ConnectFourGame(starting_player=int(turn["starting_player"]))
            for col in turn.get("moves_before_ai", []):
                game.make_move(int(col))
            if not game.is_terminal():
                keys.add(canonical_board_key(game))
    return keys


def build_stage_8d_dataset(
    output_path: str | Path,
    *,
    train_size: int = 60,
    val_size: int = 30,
    test_size: int = 45,
    start_seed: int = 1000,
    tactical_bias: float = 0.5,
    exclude_dataset_path: str | Path | None = None,
    exclude_demo_log_path: str | Path | None = None,
) -> PositionDataset:
    """Önceki veri setleri ve demo günlüğündeki pozisyonları dışlayarak sızıntısız 60/30/45 karma politikadan oluşan veri seti oluşturur."""
    excluded: set[CanonicalKey] = set()
    if exclude_dataset_path is not None and Path(exclude_dataset_path).exists():
        prior_ds = load_dataset(exclude_dataset_path)
        excluded |= extract_canonical_keys_from_dataset(prior_ds)
    if exclude_demo_log_path is not None:
        excluded |= extract_canonical_keys_from_demo_log(exclude_demo_log_path)

    ds = find_tactically_diverse_dataset(
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        start_seed=start_seed,
        max_seed_scans=100,
        tactical_bias=tactical_bias,
        max_attempts_per_dataset=15000,
        generation_policy="mixed",
        excluded_canonical_keys=excluded,
    )

    # Dışlanan anahtarlarla sıfır çakışma olduğunu ikinci kez doğrula
    new_keys = extract_canonical_keys_from_dataset(ds)
    if not new_keys.isdisjoint(excluded):
        raise RuntimeError("Data leakage detected against excluded prior datasets or demo log.")

    save_dataset(ds, output_path)
    return ds


def _evaluate_seeds_on_val_depths(
    ms_res: MultiSeedGAResult,
    val_positions: Sequence[PositionSpec],
    depths: Sequence[int] = (3, 4),
) -> dict[str, Any]:
    """Tüm tohumların en iyi kromozomlarını derinlik 3 ve 4'te sıkı doğrulama ile Validation üzerinde değerlendirir."""
    _assert_no_test_positions(val_positions, "val_positions")
    evaluator = FitnessEvaluator(reference_algorithm="minimax", verify_best_move=True)
    default_chrom = Chromosome.from_weights(DEFAULT_WEIGHTS, bounds=ms_res.base_config.bounds)
    default_by_depth = {
        d: evaluator.evaluate(default_chrom, val_positions, depth=d, verify_best_move=True)
        for d in depths
    }

    # Derinlikler arası ölçek farkını gidermek için her derinlikteki düğüm sayıları varsayılan ağırlıklara göre normalize edilir.
    per_seed_val: list[dict[str, Any]] = []
    for run in ms_res.runs:
        depth_metrics: dict[str, Any] = {}
        norm_exp_sum = 0.0
        norm_vis_sum = 0.0
        for d in depths:
            ev = evaluator.evaluate(run.best_chromosome, val_positions, depth=d, verify_best_move=True)
            base_ev = default_by_depth[d]
            red_nodes = base_ev.mean_expanded_nodes - ev.mean_expanded_nodes
            red_pct = (red_nodes / base_ev.mean_expanded_nodes) * 100.0 if base_ev.mean_expanded_nodes > 0 else 0.0
            norm_exp_sum += ev.mean_expanded_nodes / base_ev.mean_expanded_nodes
            norm_vis_sum += ev.mean_visited_nodes / base_ev.mean_visited_nodes
            depth_metrics[f"depth_{d}"] = {
                "default_expanded": round(base_ev.mean_expanded_nodes, 4),
                "evolved_expanded": round(ev.mean_expanded_nodes, 4),
                "reduction_nodes": round(red_nodes, 4),
                "reduction_percent": round(red_pct, 4),
                "default_visited": round(base_ev.mean_visited_nodes, 4),
                "evolved_visited": round(ev.mean_visited_nodes, 4),
                "improved": ev.mean_expanded_nodes < base_ev.mean_expanded_nodes,
            }

        combined_norm_exp = norm_exp_sum / len(depths)
        combined_norm_vis = norm_vis_sum / len(depths)
        per_seed_val.append(
            {
                "seed": run.seed,
                "best_weights": list(run.best_weights.to_vector()),
                "combined_norm_expanded": round(combined_norm_exp, 6),
                "combined_norm_visited": round(combined_norm_vis, 6),
                "combined_reduction_percent": round((1.0 - combined_norm_exp) * 100.0, 4),
                "elapsed_time_sec": round(run.elapsed_time_sec, 4),
                "actual_recursive_search_calls": run.evaluator_stats.actual_recursive_search_calls,
                "depths": depth_metrics,
                "history": _serialize_history(run.history),
            }
        )

    agg_by_depth: dict[str, Any] = {}
    for d in depths:
        key = f"depth_{d}"
        exps = [r["depths"][key]["evolved_expanded"] for r in per_seed_val]
        reds = [r["depths"][key]["reduction_percent"] for r in per_seed_val]
        mean_exp, std_exp = _mean_and_std(exps)
        mean_red, std_red = _mean_and_std(reds)
        agg_by_depth[key] = {
            "default_expanded": round(default_by_depth[d].mean_expanded_nodes, 4),
            "evolved_expanded_mean": round(mean_exp, 4),
            "evolved_expanded_std": round(std_exp, 4),
            "mean_reduction_percent": round(mean_red, 4),
            "std_reduction_percent": round(std_red, 4),
            "best_reduction_percent": round(max(reds), 4),
            "worst_reduction_percent": round(min(reds), 4),
        }

    comb_reds = [r["combined_reduction_percent"] for r in per_seed_val]
    mean_comb, std_comb = _mean_and_std(comb_reds)
    # En iyi tohum, birleşik normalize genişletilen düğüm oranına ve eşitlik halinde ziyaret edilen düğüm oranına göre seçilir.
    best_seed_rec = min(
        per_seed_val,
        key=lambda r: (r["combined_norm_expanded"], r["combined_norm_visited"]),
    )

    return {
        "combined_mean_reduction_percent": round(mean_comb, 4),
        "combined_std_reduction_percent": round(std_comb, 4),
        "best_seed": best_seed_rec["seed"],
        "best_seed_combined_reduction_percent": best_seed_rec["combined_reduction_percent"],
        "best_weights": best_seed_rec["best_weights"],
        "total_elapsed_sec": round(ms_res.elapsed_time_sec, 4),
        "by_depth": agg_by_depth,
        "per_seed": per_seed_val,
    }


def run_stage_8d_optimization(
    stage_8d_dir: str | Path,
    *,
    prior_dataset_path: str | Path | None = None,
    prior_t4_weights_path: str | Path | None = None,
    demo_log_path: str | Path | None = None,
    seeds: Sequence[int] = (101, 202, 303),
    population_size: int = 20,
    generations: int = 20,
) -> dict[str, Any]:
    """Aşama 8.D Adım 2'yi (Eğitim ve Optimizasyon) yalnızca yeni 60/30 Train+Val üzerinde çalıştırır (Test bölümü kilitli kalır)."""
    out_dir = Path(stage_8d_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "dataset_8d.json"
    report_path = out_dir / "stage_8d_optimization.json"

    if dataset_path.exists():
        ds = load_dataset(dataset_path)
    else:
        ds = build_stage_8d_dataset(
            dataset_path,
            train_size=60,
            val_size=30,
            test_size=45,
            start_seed=1000,
            tactical_bias=0.5,
            exclude_dataset_path=prior_dataset_path,
            exclude_demo_log_path=demo_log_path,
        )

    ds.verify_no_leakage()
    train_pos = ds.train
    val_pos = ds.validation
    experiments: list[dict[str, Any]] = []

    def _flush(status: str = "IN_PROGRESS", extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stage": "8.D-Step2",
            "status": status,
            "dataset_file": str(dataset_path),
            "dataset_seed": ds.dataset_seed,
            "dataset_stats": _dataset_stats_to_dict(ds.summarize()),
            "test_split_locked": True,
            "seeds": list(seeds),
            "experiments": experiments,
        }
        if extra:
            payload.update(extra)
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    # B0: Yeni Validation (30) üzerinde depth=3 ve depth=4 temel kıyaslaması (DEFAULT_WEIGHTS + önceki Adım 8.C T4)
    val_eval = FitnessEvaluator(reference_algorithm="minimax", verify_best_move=True)
    def_chrom = Chromosome.from_weights(DEFAULT_WEIGHTS)
    b0_baseline: dict[str, Any] = {}
    prior_t4_weights = (
        load_weights(prior_t4_weights_path)
        if prior_t4_weights_path is not None and Path(prior_t4_weights_path).exists()
        else None
    )
    for d in (3, 4):
        def_ev = val_eval.evaluate(def_chrom, val_pos, depth=d, verify_best_move=True)
        entry: dict[str, Any] = {
            "default_expanded": round(def_ev.mean_expanded_nodes, 4),
            "default_visited": round(def_ev.mean_visited_nodes, 4),
        }
        if prior_t4_weights is not None:
            t4_ev = val_eval.evaluate(Chromosome.from_weights(prior_t4_weights), val_pos, depth=d, verify_best_move=True)
            red = def_ev.mean_expanded_nodes - t4_ev.mean_expanded_nodes
            entry["prior_T4_expanded"] = round(t4_ev.mean_expanded_nodes, 4)
            entry["prior_T4_visited"] = round(t4_ev.mean_visited_nodes, 4)
            entry["prior_T4_reduction_percent"] = round((red / def_ev.mean_expanded_nodes) * 100.0, 4)
        b0_baseline[f"depth_{d}"] = entry

    _flush(extra={"baseline_validation": b0_baseline})

    # D1: Yalnızca yeni 60/30 karma veri seti (depth=3, ziyaret edilen düğüm eşitlik bozucu yok)
    d1_cfg = GAConfig(
        population_size=population_size,
        generations=generations,
        search_depth=3,
        crossover_rate=0.8,
        mutation_rate=0.25,
        mutation_scale=0.15,
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        use_visited_tiebreak=False,
        multi_depth_depths=None,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )
    d1_ms = run_multi_seed_ga(d1_cfg, seeds=seeds, train_positions=train_pos, val_positions=val_pos)
    d1_eval = _evaluate_seeds_on_val_depths(d1_ms, val_pos, depths=(3, 4))
    experiments.append(
        {
            "label": "D1",
            "note": "New 60/30 mixed dataset only (depth=3, no visited tiebreak).",
            "config": d1_cfg.to_dict(),
            **d1_eval,
        }
    )
    _flush(extra={"baseline_validation": b0_baseline})

    # D2: Ziyaret edilen düğüm (Visited Nodes) eşitlik bozucusunu ekle
    d2_cfg = GAConfig(
        population_size=population_size,
        generations=generations,
        search_depth=3,
        crossover_rate=0.8,
        mutation_rate=0.25,
        mutation_scale=0.15,
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        use_visited_tiebreak=True,
        multi_depth_depths=None,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )
    d2_ms = run_multi_seed_ga(d2_cfg, seeds=seeds, train_positions=train_pos, val_positions=val_pos)
    d2_eval = _evaluate_seeds_on_val_depths(d2_ms, val_pos, depths=(3, 4))
    experiments.append(
        {
            "label": "D2",
            "note": "New 60/30 mixed dataset + Visited Nodes secondary tie-breaker (depth=3).",
            "config": d2_cfg.to_dict(),
            **d2_eval,
        }
    )
    _flush(extra={"baseline_validation": b0_baseline})

    # D3: Normalize Çoklu Derinlik Uygunluğu (depth=3 ve depth=4) + Ziyaret Edilen Düğüm eşitlik bozucusunu ekle
    d3_cfg = GAConfig(
        population_size=population_size,
        generations=generations,
        search_depth=4,
        crossover_rate=0.8,
        mutation_rate=0.25,
        mutation_scale=0.15,
        tournament_size=3,
        elitism_count=2,
        derived_ratio=0.4,
        perturbation_scale=0.15,
        use_visited_tiebreak=True,
        multi_depth_depths=(3, 4),
        multi_depth_weights=(0.5, 0.5),
        verify_best_move_training=False,
        verify_best_move_final=True,
    )
    d3_ms = run_multi_seed_ga(d3_cfg, seeds=seeds, train_positions=train_pos, val_positions=val_pos)
    d3_eval = _evaluate_seeds_on_val_depths(d3_ms, val_pos, depths=(3, 4))
    experiments.append(
        {
            "label": "D3",
            "note": "Normalized Multi-Depth Fitness (depth=3,4) + Visited Nodes tie-breaker.",
            "config": d3_cfg.to_dict(),
            **d3_eval,
        }
    )
    _flush(extra={"baseline_validation": b0_baseline})

    # D4 (Koşullu): Yalnızca D3 her iki derinlikte >= %2.5 azalmaya ulaşamazsa gen sınırları + mutation_scale incelemesi yap
    d3_r3 = d3_eval["by_depth"]["depth_3"]["mean_reduction_percent"]
    d3_r4 = d3_eval["by_depth"]["depth_4"]["mean_reduction_percent"]
    if d3_r3 < 2.5 or d3_r4 < 2.5:
        refined_bounds = build_gene_bounds(
            [
                (5_000.0, 20_000.0),
                (2_000.0, 12_000.0),
                (0.0, 100.0),
                (0.0, 400.0),
                (0.0, 150.0),
                (0.0, 150.0),
                (-2_500.0, 0.0),
            ]
        )
        d4_cfg = GAConfig(
            population_size=population_size,
            generations=generations,
            search_depth=4,
            crossover_rate=0.8,
            mutation_rate=0.25,
            mutation_scale=0.08,
            tournament_size=3,
            elitism_count=2,
            derived_ratio=0.5,
            perturbation_scale=0.10,
            bounds=refined_bounds,
            use_visited_tiebreak=True,
            multi_depth_depths=(3, 4),
            multi_depth_weights=(0.5, 0.5),
            verify_best_move_training=False,
            verify_best_move_final=True,
        )
        d4_ms = run_multi_seed_ga(d4_cfg, seeds=seeds, train_positions=train_pos, val_positions=val_pos)
        d4_eval = _evaluate_seeds_on_val_depths(d4_ms, val_pos, depths=(3, 4))
        experiments.append(
            {
                "label": "D4",
                "note": (
                    "Conditional bounds & mutation_scale study (refined bounds, mutation_scale=0.08, "
                    "derived_ratio=0.5) on Multi-Depth (3,4) + Visited tie-breaker."
                ),
                "config": d4_cfg.to_dict(),
                **d4_eval,
            }
        )
        _flush(extra={"baseline_validation": b0_baseline})

    # Genel olarak en iyi deneyi ve aday ağırlıkları yalnızca Validation sonuçlarına göre seç (Test verisine kesinlikle dokunulmaz)
    best_exp = max(
        experiments,
        key=lambda e: (
            e["combined_mean_reduction_percent"],
            -e["combined_std_reduction_percent"],
            -e["total_elapsed_sec"],
        ),
    )
    selected_weights = MoveOrderingWeights.from_vector(best_exp["best_weights"])
    cand_weights_file = save_weights(selected_weights, out_dir / "stage_8d_candidate_weights.json")

    return _flush(
        status="COMPLETED",
        extra={
            "baseline_validation": b0_baseline,
            "selected_experiment": best_exp["label"],
            "selected_seed": best_exp["best_seed"],
            "selected_weights": list(selected_weights.to_vector()),
            "candidate_weights_file": str(cand_weights_file),
        },
    )


def _measure_interleaved_group_median_time(
    positions: Sequence[PositionSpec | ConnectFourGame],
    depth: int,
    weight_map: dict[str, MoveOrderingWeights],
    timing_repeats: int,
) -> dict[str, dict[str, Any]]:
    """Düğüm metriklerini ve adil N-yönlü dönüşümlü medyan süre ölçümünü (ısınma geçişi + döndürülmüş sıra) hesaplar."""
    valid_depth = _validate_positive_int(depth, "depth")
    valid_repeats = _validate_positive_int(timing_repeats, "timing_repeats")
    if not positions:
        raise ValueError("positions must be non-empty.")
    if not weight_map:
        raise ValueError("weight_map must be non-empty.")

    labels = list(weight_map.keys())
    orderers = {label: create_weighted_orderer(w) for label, w in weight_map.items()}
    games = [p.to_game() if isinstance(p, PositionSpec) else p.clone() for p in positions]
    n = len(games)

    def _run_pass(orderer: Any, record_nodes: bool) -> tuple[float, list[int], list[int], list[int], list[int]]:
        exp_l: list[int] = []
        vis_l: list[int] = []
        eval_l: list[int] = []
        cut_l: list[int] = []
        start = time.perf_counter()
        for g in games:
            res = alphabeta_search(g.clone(), depth=valid_depth, move_orderer=orderer)
            if record_nodes:
                exp_l.append(res.stats.visited_nodes - res.stats.evaluated_nodes)
                vis_l.append(res.stats.visited_nodes)
                eval_l.append(res.stats.evaluated_nodes)
                cut_l.append(res.stats.cutoffs)
        return time.perf_counter() - start, exp_l, vis_l, eval_l, cut_l

    # Süresiz ısınma geçişi ve deterministik düğüm metriklerinin kaydı
    node_records: dict[str, tuple[list[int], list[int], list[int], list[int]]] = {}
    for label in labels:
        _, exp_l, vis_l, eval_l, cut_l = _run_pass(orderers[label], record_nodes=True)
        node_records[label] = (exp_l, vis_l, eval_l, cut_l)

    # Sıra yanlılığını dengelemek için her tekrarda çöp toplama uygulanır ve değerlendirme sırası döngüsel olarak kaydırılır.
    times_by_label: dict[str, list[float]] = {label: [] for label in labels}
    num_labels = len(labels)
    for rep in range(valid_repeats):
        gc.collect()
        shift = rep % num_labels
        rotated = labels[shift:] + labels[:shift]
        for label in rotated:
            elapsed, *_ = _run_pass(orderers[label], record_nodes=False)
            times_by_label[label].append(elapsed)

    packed: dict[str, dict[str, Any]] = {}
    for label in labels:
        exp_l, vis_l, eval_l, cut_l = node_records[label]
        times = times_by_label[label]
        total_exp = sum(exp_l)
        total_vis = sum(vis_l)
        total_eval = sum(eval_l)
        total_cut = sum(cut_l)
        median_sec = statistics.median(times)
        sorted_t = sorted(times)
        q1 = sorted_t[len(sorted_t) // 4]
        q3 = sorted_t[(3 * len(sorted_t)) // 4]
        packed[label] = {
            "depth": valid_depth,
            "num_positions": n,
            "timing_repeats": valid_repeats,
            "timing_mode": "interleaved_group_warmup",
            "total_expanded_nodes": total_exp,
            "mean_expanded_nodes": round(total_exp / n, 4),
            "total_visited_nodes": total_vis,
            "mean_visited_nodes": round(total_vis / n, 4),
            "total_evaluated_nodes": total_eval,
            "mean_evaluated_nodes": round(total_eval / n, 4),
            "total_cutoffs": total_cut,
            "mean_cutoffs": round(total_cut / n, 4),
            "median_total_time_sec": round(median_sec, 6),
            "median_time_per_position_ms": round((median_sec / n) * 1000.0, 4),
            "iqr_total_time_sec": round(q3 - q1, 6),
            "pass_times_sec": [round(t, 6) for t in times],
        }
    return packed


def _compute_relative_comparison(base_m: dict[str, Any], cand_m: dict[str, Any]) -> dict[str, Any]:
    def _pct_red(base: float, new: float) -> float:
        if base == 0.0:
            return 0.0
        return round(((base - new) / base) * 100.0, 4)

    exp_red = base_m["mean_expanded_nodes"] - cand_m["mean_expanded_nodes"]
    vis_red = base_m["mean_visited_nodes"] - cand_m["mean_visited_nodes"]
    eval_red = base_m["mean_evaluated_nodes"] - cand_m["mean_evaluated_nodes"]
    cut_diff = cand_m["mean_cutoffs"] - base_m["mean_cutoffs"]
    time_diff_ms = cand_m["median_time_per_position_ms"] - base_m["median_time_per_position_ms"]
    return {
        "expanded_nodes_reduction_mean": round(exp_red, 4),
        "expanded_nodes_reduction_percent": _pct_red(
            base_m["mean_expanded_nodes"], cand_m["mean_expanded_nodes"]
        ),
        "visited_nodes_reduction_mean": round(vis_red, 4),
        "visited_nodes_reduction_percent": _pct_red(
            base_m["mean_visited_nodes"], cand_m["mean_visited_nodes"]
        ),
        "evaluated_nodes_reduction_mean": round(eval_red, 4),
        "evaluated_nodes_reduction_percent": _pct_red(
            base_m["mean_evaluated_nodes"], cand_m["mean_evaluated_nodes"]
        ),
        "cutoffs_change_mean": round(cut_diff, 4),
        "median_time_diff_ms_per_pos": round(time_diff_ms, 4),
        "median_time_change_percent": round(
            ((cand_m["median_total_time_sec"] - base_m["median_total_time_sec"])
             / base_m["median_total_time_sec"]) * 100.0,
            4,
        )
        if base_m["median_total_time_sec"] > 0.0
        else 0.0,
        "faster_than_baseline": cand_m["median_total_time_sec"] < base_m["median_total_time_sec"],
        "improved_expanded_nodes": cand_m["mean_expanded_nodes"] < base_m["mean_expanded_nodes"],
    }


def evaluate_three_way_comparison_on_positions(
    positions: Sequence[PositionSpec | ConnectFourGame],
    *,
    depths: Sequence[int] = (3, 4),
    default_weights: MoveOrderingWeights = DEFAULT_WEIGHTS,
    prior_t4_weights: MoveOrderingWeights,
    d2_weights: MoveOrderingWeights,
    timing_repeats: int = 7,
    verify_best_move: bool = True,
) -> list[dict[str, Any]]:
    """DEFAULT_WEIGHTS, Önceki T4 ve D2 ağırlıklarını aynı derinliklerde tüm 6 metrik üzerinden karşılaştırır."""
    if not positions:
        raise ValueError("positions must be non-empty.")

    weight_map = {
        "default": default_weights,
        "prior_t4": prior_t4_weights,
        "d2_seed_101": d2_weights,
    }
    chrom_map = {label: Chromosome.from_weights(w) for label, w in weight_map.items()}
    results: list[dict[str, Any]] = []

    for depth in depths:
        valid_depth = _validate_positive_int(depth, "depth")
        evaluator = FitnessEvaluator(reference_algorithm="minimax", verify_best_move=verify_best_move)

        verification_status: dict[str, dict[str, Any]] = {}
        for label, chrom in chrom_map.items():
            ev = evaluator.evaluate(chrom, positions, depth=valid_depth, verify_best_move=verify_best_move)
            verification_status[label] = {
                "minimax_agreement_rate": 1.0,
                "verified_best_move": ev.verified_best_move,
                "reference_algorithm": ev.reference_algorithm,
            }

        metrics_by_model = _measure_interleaved_group_median_time(
            positions, valid_depth, weight_map, timing_repeats
        )

        results.append(
            {
                "depth": valid_depth,
                "num_positions": len(positions),
                "minimax_agreement_rate": 1.0,
                "verified_best_move": verify_best_move,
                "verification": verification_status,
                "metrics": metrics_by_model,
                "comparisons": {
                    "prior_t4_vs_default": _compute_relative_comparison(
                        metrics_by_model["default"], metrics_by_model["prior_t4"]
                    ),
                    "d2_vs_default": _compute_relative_comparison(
                        metrics_by_model["default"], metrics_by_model["d2_seed_101"]
                    ),
                    "d2_vs_prior_t4": _compute_relative_comparison(
                        metrics_by_model["prior_t4"], metrics_by_model["d2_seed_101"]
                    ),
                },
            }
        )

    return results


def replay_demo_log_three_way(
    demo_log_path: str | Path,
    *,
    prior_t4_weights: MoveOrderingWeights,
    d2_weights: MoveOrderingWeights,
    default_weights: MoveOrderingWeights = DEFAULT_WEIGHTS,
    timing_repeats: int = 7,
) -> dict[str, Any]:
    """Kaydedilmiş demo_play pozisyonlarını adil süre ölçümüyle DEFAULT, Önceki T4 ve D2 ağırlıkları üzerinden yeniden değerlendirir."""
    source = Path(demo_log_path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    sessions = raw.get("sessions", [])
    if not isinstance(sessions, list) or not sessions:
        raise ValueError(f"No sessions found in demo log: {source}")

    weight_map = {
        "default": default_weights,
        "prior_t4": prior_t4_weights,
        "d2_seed_101": d2_weights,
    }
    orderers = {label: create_weighted_orderer(w) for label, w in weight_map.items()}

    session_reports: list[dict[str, Any]] = []
    all_games_by_depth: dict[int, list[ConnectFourGame]] = {}

    for session in sessions:
        ai_turns = session.get("ai_turns", [])
        if not ai_turns:
            continue

        turn_games: list[ConnectFourGame] = []
        session_depth = int(session["search_depth"])
        recorded_scores: list[int] = []

        for turn in ai_turns:
            starter = int(turn["starting_player"])
            game = ConnectFourGame(starting_player=starter)
            for col in turn["moves_before_ai"]:
                game.make_move(int(col))
            if game.is_terminal():
                raise ValueError(f"Demo turn {turn.get('turn_index')} in {session['session_id']} is terminal.")
            turn_games.append(game)
            recorded_scores.append(int(turn["minimax_score"]))
            all_games_by_depth.setdefault(int(turn["depth"]), []).append(game)

        comp = evaluate_three_way_comparison_on_positions(
            turn_games,
            depths=(session_depth,),
            default_weights=default_weights,
            prior_t4_weights=prior_t4_weights,
            d2_weights=d2_weights,
            timing_repeats=timing_repeats,
            verify_best_move=True,
        )[0]

        # Üç ağırlık kümesinin de demo günlüğünde kayıtlı orijinal Minimax skorlarıyla birebir uyuştuğunu doğrula.
        for idx, g in enumerate(turn_games):
            for label, orderer in orderers.items():
                res = alphabeta_search(g.clone(), depth=session_depth, move_orderer=orderer)
                if res.best_score != recorded_scores[idx]:
                    raise RuntimeError(
                        f"Demo score mismatch for {label} in {session['session_id']} turn {idx + 1}: "
                        f"recorded={recorded_scores[idx]}, got={res.best_score}."
                    )

        session_reports.append(
            {
                "session_id": session["session_id"],
                "status": session.get("status"),
                "depth": session_depth,
                "num_ai_turns": len(turn_games),
                "matches_recorded_minimax_scores": True,
                "evaluation": comp,
            }
        )

    overall_by_depth: list[dict[str, Any]] = []
    for depth_val, games in sorted(all_games_by_depth.items()):
        overall_by_depth.append(
            evaluate_three_way_comparison_on_positions(
                games,
                depths=(depth_val,),
                default_weights=default_weights,
                prior_t4_weights=prior_t4_weights,
                d2_weights=d2_weights,
                timing_repeats=timing_repeats,
                verify_best_move=True,
            )[0]
        )

    return {
        "demo_log_file": str(source),
        "timing_repeats": timing_repeats,
        "num_sessions_evaluated": len(session_reports),
        "sessions": session_reports,
        "overall_by_depth": overall_by_depth,
    }


def generate_stage_8d_plots(
    opt_report: dict[str, Any],
    final_eval_report: dict[str, Any],
    output_dir: str | Path,
) -> list[str]:
    """Aşama 8.D yakınsama eğrilerini ve 3-yönlü Test/Demo karşılaştırma grafiklerini oluşturur."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []

    experiments = opt_report.get("experiments", [])

    # Grafik 1: Yakınsama Eğrileri (kayıtlı geçmişten nesil bazında)
    single_depth_exps = [e for e in experiments if e.get("label") in ("D1", "D2")]
    multi_depth_exps = [e for e in experiments if e.get("label") in ("D3", "D4")]
    if single_depth_exps or multi_depth_exps:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # Sol panel: D1 ve D2 (depth=3, Train ortalama genişletilen düğüm = -best_fitness)
        colors_sd = {"D1": "#4C78A8", "D2": "#54A24B"}
        for exp in single_depth_exps:
            label = exp["label"]
            per_seed = exp.get("per_seed", [])
            if not per_seed or not per_seed[0].get("history"):
                continue
            gens = [h["generation"] for h in per_seed[0]["history"]]
            seed_curves = [[-h["best_fitness"] for h in s["history"]] for s in per_seed if s.get("history")]
            mean_curve = [sum(col) / len(col) for col in zip(*seed_curves)]
            min_curve = [min(col) for col in zip(*seed_curves)]
            max_curve = [max(col) for col in zip(*seed_curves)]
            c = colors_sd.get(label, "#4C78A8")
            axes[0].plot(gens, mean_curve, marker="o", markersize=3.5, linewidth=2.0, color=c, label=f"{label} Mean (3 seeds)")
            axes[0].fill_between(gens, min_curve, max_curve, color=c, alpha=0.14)
        axes[0].set_title("Single-Depth (d=3) Training Convergence (Train=60)")
        axes[0].set_xlabel("Generation")
        axes[0].set_ylabel("Best Train Mean Expanded Nodes (Lower is Better)")
        axes[0].grid(linestyle=":", alpha=0.6)
        axes[0].legend(fontsize=8)

        # Sağ panel: D3 ve D4 (Çoklu Derinlik d=3,4, normalize ortalama genişletilen oran = -best_fitness)
        colors_md = {"D3": "#F58518", "D4": "#B279A2"}
        for exp in multi_depth_exps:
            label = exp["label"]
            per_seed = exp.get("per_seed", [])
            if not per_seed or not per_seed[0].get("history"):
                continue
            gens = [h["generation"] for h in per_seed[0]["history"]]
            seed_curves = [[-h["best_fitness"] for h in s["history"]] for s in per_seed if s.get("history")]
            mean_curve = [sum(col) / len(col) for col in zip(*seed_curves)]
            min_curve = [min(col) for col in zip(*seed_curves)]
            max_curve = [max(col) for col in zip(*seed_curves)]
            c = colors_md.get(label, "#F58518")
            axes[1].plot(gens, mean_curve, marker="s", markersize=3.5, linewidth=2.0, color=c, label=f"{label} Mean (3 seeds)")
            axes[1].fill_between(gens, min_curve, max_curve, color=c, alpha=0.14)
        axes[1].axhline(1.0, color="#E45756", linestyle="--", linewidth=1.4, label="DEFAULT_WEIGHTS (1.000)")
        axes[1].set_title("Multi-Depth (d=3,4) Training Convergence (Train=60)")
        axes[1].set_xlabel("Generation")
        axes[1].set_ylabel("Best Train Normalized Expanded Ratio (Lower is Better)")
        axes[1].grid(linestyle=":", alpha=0.6)
        axes[1].legend(fontsize=8)

        fig.suptitle("EvoSearch AI – Stage 8.D GA Convergence Curves (Training History)", fontsize=12)
        fig.tight_layout()
        conv_plot = out_path / "stage_8d_convergence_curves.png"
        fig.savefig(conv_plot, dpi=150)
        plt.close(fig)
        generated_files.append(str(conv_plot))

    # Grafik 2: Test (d=3, d=4) ve Demo (d=4) üzerinde 3-Yönlü Karşılaştırma (DEFAULT, Önceki T4 ve D2)
    test_eval = final_eval_report.get("test_evaluation", [])
    demo_overall = final_eval_report.get("demo_replay_evaluation", {}).get("overall_by_depth", [])
    bar_groups: list[str] = []
    def_exp: list[float] = []
    t4_exp: list[float] = []
    d2_exp: list[float] = []
    def_ms: list[float] = []
    t4_ms: list[float] = []
    d2_ms: list[float] = []

    for item in test_eval:
        bar_groups.append(f"Test ({item['num_positions']})\nd={item['depth']}")
        m = item["metrics"]
        def_exp.append(m["default"]["mean_expanded_nodes"])
        t4_exp.append(m["prior_t4"]["mean_expanded_nodes"])
        d2_exp.append(m["d2_seed_101"]["mean_expanded_nodes"])
        def_ms.append(m["default"]["median_time_per_position_ms"])
        t4_ms.append(m["prior_t4"]["median_time_per_position_ms"])
        d2_ms.append(m["d2_seed_101"]["median_time_per_position_ms"])

    for item in demo_overall:
        bar_groups.append(f"Demo ({item['num_positions']})\nd={item['depth']}")
        m = item["metrics"]
        def_exp.append(m["default"]["mean_expanded_nodes"])
        t4_exp.append(m["prior_t4"]["mean_expanded_nodes"])
        d2_exp.append(m["d2_seed_101"]["mean_expanded_nodes"])
        def_ms.append(m["default"]["median_time_per_position_ms"])
        t4_ms.append(m["prior_t4"]["median_time_per_position_ms"])
        d2_ms.append(m["d2_seed_101"]["median_time_per_position_ms"])

    if bar_groups:
        fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
        x = list(range(len(bar_groups)))
        w = 0.25

        b1 = axes2[0].bar([i - w for i in x], def_exp, w, label="DEFAULT_WEIGHTS", color="#E45756")
        b2 = axes2[0].bar(x, t4_exp, w, label="Prior T4 (8.C)", color="#F58518")
        b3 = axes2[0].bar([i + w for i in x], d2_exp, w, label="D2 seed=101 (8.D)", color="#54A24B")
        axes2[0].set_xticks(x)
        axes2[0].set_xticklabels(bar_groups)
        axes2[0].set_ylabel("Mean Expanded Nodes (Lower is Better)")
        axes2[0].set_title("Expanded Nodes: DEFAULT vs Prior T4 vs D2")
        axes2[0].grid(axis="y", linestyle=":", alpha=0.6)
        axes2[0].legend(fontsize=8)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                axes2[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

        t1 = axes2[1].bar([i - w for i in x], def_ms, w, label="DEFAULT_WEIGHTS", color="#E45756")
        t2 = axes2[1].bar(x, t4_ms, w, label="Prior T4 (8.C)", color="#F58518")
        t3 = axes2[1].bar([i + w for i in x], d2_ms, w, label="D2 seed=101 (8.D)", color="#54A24B")
        axes2[1].set_xticks(x)
        axes2[1].set_xticklabels(bar_groups)
        axes2[1].set_ylabel("Fair Median Time / Position (ms)")
        axes2[1].set_title("Fair Median Execution Time (Interleaved Warm-up)")
        axes2[1].grid(axis="y", linestyle=":", alpha=0.6)
        axes2[1].legend(fontsize=8)
        for bars in (t1, t2, t3):
            for bar in bars:
                h = bar.get_height()
                axes2[1].text(bar.get_x() + bar.get_width() / 2.0, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

        fig2.suptitle("EvoSearch AI – Stage 8.D Final Evaluation (Test 45 & Demo 18)", fontsize=12)
        fig2.tight_layout()
        comp_plot = out_path / "stage_8d_test_and_demo_comparison.png"
        fig2.savefig(comp_plot, dpi=150)
        plt.close(fig2)
        generated_files.append(str(comp_plot))

    return generated_files


def run_stage_8d_final_evaluation(
    stage_8d_dir: str | Path,
    *,
    prior_t4_weights_path: str | Path,
    demo_log_path: str | Path | None = None,
    source_label: str = "D2",
    timing_repeats: int = 7,
) -> dict[str, Any]:
    """Kilitli Test (45) ve Demo üzerinde yeniden eğitim yapmadan Aşama 8.D Adım 3 tek seferlik nihai değerlendirmesini çalıştırır."""
    out_dir = Path(stage_8d_dir)
    opt_path = out_dir / "stage_8d_optimization.json"
    dataset_path = out_dir / "dataset_8d.json"
    cand_weights_path = out_dir / "stage_8d_candidate_weights.json"

    opt_data = json.loads(opt_path.read_text(encoding="utf-8"))
    dataset = load_dataset(dataset_path)
    dataset.verify_no_leakage()

    chosen_entry = next((e for e in opt_data.get("experiments", []) if e.get("label") == source_label), None)
    if chosen_entry is None:
        raise ValueError(f"Experiment {source_label!r} not found in {opt_path}.")

    # Aday ağırlık dosyasının Validation ile seçilen deneyin ağırlıklarıyla birebir eşleştiğini doğrula.
    d2_weights = load_weights(cand_weights_path)
    expected_vec = tuple(float(x) for x in chosen_entry["best_weights"])
    if d2_weights.to_vector() != expected_vec:
        raise ValueError("Candidate weights file does not match selected experiment weights.")

    prior_t4_weights = load_weights(prior_t4_weights_path)
    chosen_seed = int(chosen_entry["best_seed"])

    final_weights_file = save_weights(d2_weights, out_dir / "stage_8d_final_weights.json")
    final_config_payload = {
        "stage": "8.D-Step3",
        "selected_from_experiment": source_label,
        "selected_seed_from_validation": chosen_seed,
        "retrained": False,
        "dataset_file": str(dataset_path),
        "dataset_seed": dataset.dataset_seed,
        "split_sizes": {
            "train": len(dataset.train),
            "validation": len(dataset.validation),
            "test": len(dataset.test),
        },
        "ga_config": chosen_entry["config"],
        "seeds": opt_data["seeds"],
        "default_weights_vector": list(DEFAULT_WEIGHTS.to_vector()),
        "prior_t4_weights_vector": list(prior_t4_weights.to_vector()),
        "d2_selected_weights_vector": list(d2_weights.to_vector()),
    }
    final_config_file = out_dir / "stage_8d_final_config.json"
    final_config_file.write_text(json.dumps(final_config_payload, indent=2), encoding="utf-8")

    # Ayrı tutulan Test (45) bölümü üzerinde derinlik 3 ve 4'te tek seferlik nihai değerlendirme
    test_eval = evaluate_three_way_comparison_on_positions(
        dataset.test,
        depths=(3, 4),
        default_weights=DEFAULT_WEIGHTS,
        prior_t4_weights=prior_t4_weights,
        d2_weights=d2_weights,
        timing_repeats=timing_repeats,
        verify_best_move=True,
    )

    demo_eval: dict[str, Any] = {}
    if demo_log_path is not None and Path(demo_log_path).exists():
        demo_eval = replay_demo_log_three_way(
            demo_log_path,
            prior_t4_weights=prior_t4_weights,
            d2_weights=d2_weights,
            default_weights=DEFAULT_WEIGHTS,
            timing_repeats=timing_repeats,
        )

    report: dict[str, Any] = {
        "stage": "8.D-Step3",
        "selected_from_experiment": source_label,
        "selected_seed_from_validation": chosen_seed,
        "retrained": False,
        "final_weights_file": str(final_weights_file),
        "final_config_file": str(final_config_file),
        "default_weights": list(DEFAULT_WEIGHTS.to_vector()),
        "prior_t4_weights": list(prior_t4_weights.to_vector()),
        "d2_selected_weights": list(d2_weights.to_vector()),
        "timing_repeats": timing_repeats,
        "test_evaluation": test_eval,
        "demo_replay_evaluation": demo_eval,
    }

    plot_files = generate_stage_8d_plots(opt_data, report, out_dir)
    report["plot_files"] = plot_files

    report_path = out_dir / "stage_8d_final_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
