"""Genetik Algoritma ana evrim döngüsü, elitizm, geçmiş takibi ve çoklu tohum (multi-seed) çalıştırıcı.

Başlangıç hiperparametre varsayılanları üzerine not:
    `GAConfig` içindeki varsayılanlar (`population_size=20`, `generations=15`,
    `search_depth=3`, `mutation_rate=0.25`) ve `DEFAULT_SPLIT_SIZES` (`18/12/18`),
    önceki temel belirtime (`Population=30`, `Generations=50`, `Depth=4`,
    `Mutation Rate=1/7`, `Dataset Sizes=30/15/30`) kıyasla hızlı yineleme ve test
    için seçilmiş başlangıç geliştirme ayarlarıdır. Nihai hiperparametreler Pilot
    Deney ve ayarlama (tuning) aşamasında ampirik olarak belirlenecektir.
"""

from __future__ import annotations

import json
import math
import random
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from src.game import ConnectFourGame
from src.search import DEFAULT_WEIGHTS, MoveOrderingWeights

from .chromosome import (
    DEFAULT_GENE_BOUNDS,
    Chromosome,
    GeneBound,
    _validate_finite_number,
    _validate_positive_int,
    initialize_population,
    validate_bounds,
)
from .fitness import (
    EvaluatorStats,
    FitnessEvaluation,
    FitnessEvaluator,
    _validate_reference_algorithm,
)
from .operators import (
    _resolve_mutation_scales,
    _validate_probability,
    arithmetic_crossover,
    gaussian_mutation,
    tournament_selection,
)
from .positions import PositionSpec


def _validate_non_negative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be an integer >= 0, got {value!r}.")
    return value


def _validate_strict_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be a strict int, got {value!r}.")
    return value


def _assert_no_test_positions(
    positions: Sequence[PositionSpec | ConnectFourGame],
    label: str,
) -> None:
    if isinstance(positions, (str, bytes)) or not isinstance(positions, Sequence) or len(positions) == 0:
        raise ValueError(f"{label} must be a non-empty sequence of PositionSpec or ConnectFourGame.")
    # Veri sızıntısını önlemek için 'test' bölümündeki pozisyonların eğitim/doğrulamada kullanılması engellenir
    for idx, item in enumerate(positions):
        if isinstance(item, PositionSpec) and item.split == "test":
            raise ValueError(
                f"{label}[{idx}] ({item.position_id!r}) belongs to 'test' split; "
                "test positions must never be used during training or validation selection."
            )


def _mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / n
    return mean_val, math.sqrt(variance)


@dataclass(frozen=True)
class GAConfig:
    """Gerçek Kodlu Genetik Algoritma (Real-Coded GA) çalıştırması için yapılandırma parametreleri.

    Bu varsayılanlar başlangıç geliştirme parametreleridir; nihai ayarlanmış değerler
    Pilot Deney aşamasında ampirik olarak seçilir.
    """

    population_size: int = 20
    generations: int = 15
    search_depth: int = 3
    crossover_rate: float = 0.8
    mutation_rate: float = 0.25
    mutation_scale: float | tuple[float, ...] = 0.1
    tournament_size: int = 3
    elitism_count: int = 2
    derived_ratio: float = 0.4
    perturbation_scale: float = 0.15
    per_gene_alpha: bool = False
    bounds: tuple[GeneBound, ...] = DEFAULT_GENE_BOUNDS
    reference_algorithm: str = "auto"
    verify_best_move_training: bool = False
    verify_best_move_final: bool = True
    seed: int = 42
    use_visited_tiebreak: bool = False
    multi_depth_depths: tuple[int, ...] | None = None
    multi_depth_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        pop_size = _validate_positive_int(self.population_size, "population_size")
        gens = _validate_positive_int(self.generations, "generations")
        depth = _validate_positive_int(self.search_depth, "search_depth")
        c_rate = _validate_probability(self.crossover_rate, "crossover_rate")
        m_rate = _validate_probability(self.mutation_rate, "mutation_rate")
        resolved_scales = _resolve_mutation_scales(self.mutation_scale)
        t_size = _validate_positive_int(self.tournament_size, "tournament_size")
        if t_size > pop_size:
            raise ValueError(f"tournament_size ({t_size}) cannot exceed population_size ({pop_size}).")

        elitism = _validate_non_negative_int(self.elitism_count, "elitism_count")
        if elitism > pop_size:
            raise ValueError(f"elitism_count ({elitism}) cannot exceed population_size ({pop_size}).")

        d_ratio = _validate_probability(self.derived_ratio, "derived_ratio")
        p_scale = _validate_finite_number(self.perturbation_scale, "perturbation_scale")
        if p_scale < 0.0:
            raise ValueError(f"perturbation_scale must be >= 0.0, got {p_scale}.")
        if not isinstance(self.per_gene_alpha, bool):
            raise ValueError(f"per_gene_alpha must be a bool, got {self.per_gene_alpha!r}.")

        valid_bounds = validate_bounds(self.bounds)
        Chromosome.from_weights(DEFAULT_WEIGHTS, bounds=valid_bounds)
        valid_ref_alg = _validate_reference_algorithm(self.reference_algorithm)

        if not isinstance(self.verify_best_move_training, bool):
            raise ValueError(
                f"verify_best_move_training must be a bool, got {self.verify_best_move_training!r}."
            )
        if not isinstance(self.verify_best_move_final, bool):
            raise ValueError(f"verify_best_move_final must be a bool, got {self.verify_best_move_final!r}.")
        valid_seed = _validate_strict_int(self.seed, "seed")
        if not isinstance(self.use_visited_tiebreak, bool):
            raise ValueError(f"use_visited_tiebreak must be a bool, got {self.use_visited_tiebreak!r}.")

        valid_md_depths: tuple[int, ...] | None = None
        if self.multi_depth_depths is not None:
            if (
                isinstance(self.multi_depth_depths, (str, bytes))
                or not isinstance(self.multi_depth_depths, Sequence)
                or len(self.multi_depth_depths) == 0
            ):
                raise ValueError("multi_depth_depths must be a non-empty sequence of positive ints or None.")
            valid_md_depths = tuple(
                _validate_positive_int(d, f"multi_depth_depths[{i}]")
                for i, d in enumerate(self.multi_depth_depths)
            )
            if len(set(valid_md_depths)) != len(valid_md_depths):
                raise ValueError(f"multi_depth_depths must not contain duplicates: {valid_md_depths}.")

        valid_md_weights: tuple[float, ...] | None = None
        if self.multi_depth_weights is not None:
            if valid_md_depths is None:
                raise ValueError("multi_depth_weights requires multi_depth_depths to be set.")
            if (
                isinstance(self.multi_depth_weights, (str, bytes))
                or not isinstance(self.multi_depth_weights, Sequence)
                or len(self.multi_depth_weights) != len(valid_md_depths)
            ):
                raise ValueError("multi_depth_weights length must match multi_depth_depths.")
            parsed_w = tuple(
                _validate_finite_number(w, f"multi_depth_weights[{i}]")
                for i, w in enumerate(self.multi_depth_weights)
            )
            if any(w <= 0.0 for w in parsed_w):
                raise ValueError("All multi_depth_weights must be > 0.0.")
            valid_md_weights = parsed_w

        normalized_scale: float | tuple[float, ...]
        if isinstance(self.mutation_scale, Sequence) and not isinstance(self.mutation_scale, (str, bytes)):
            normalized_scale = resolved_scales
        else:
            normalized_scale = resolved_scales[0]

        object.__setattr__(self, "population_size", pop_size)
        object.__setattr__(self, "generations", gens)
        object.__setattr__(self, "search_depth", depth)
        object.__setattr__(self, "crossover_rate", c_rate)
        object.__setattr__(self, "mutation_rate", m_rate)
        object.__setattr__(self, "mutation_scale", normalized_scale)
        object.__setattr__(self, "tournament_size", t_size)
        object.__setattr__(self, "elitism_count", elitism)
        object.__setattr__(self, "derived_ratio", d_ratio)
        object.__setattr__(self, "perturbation_scale", p_scale)
        object.__setattr__(self, "bounds", valid_bounds)
        object.__setattr__(self, "reference_algorithm", valid_ref_alg)
        object.__setattr__(self, "seed", valid_seed)
        object.__setattr__(self, "multi_depth_depths", valid_md_depths)
        object.__setattr__(self, "multi_depth_weights", valid_md_weights)

    def to_dict(self) -> dict[str, Any]:
        return {
            "population_size": self.population_size,
            "generations": self.generations,
            "search_depth": self.search_depth,
            "crossover_rate": self.crossover_rate,
            "mutation_rate": self.mutation_rate,
            "mutation_scale": (
                list(self.mutation_scale)
                if isinstance(self.mutation_scale, tuple)
                else self.mutation_scale
            ),
            "tournament_size": self.tournament_size,
            "elitism_count": self.elitism_count,
            "derived_ratio": self.derived_ratio,
            "perturbation_scale": self.perturbation_scale,
            "per_gene_alpha": self.per_gene_alpha,
            "bounds": [
                {"name": b.name, "lower": b.lower, "upper": b.upper}
                for b in self.bounds
            ],
            "reference_algorithm": self.reference_algorithm,
            "verify_best_move_training": self.verify_best_move_training,
            "verify_best_move_final": self.verify_best_move_final,
            "seed": self.seed,
            "use_visited_tiebreak": self.use_visited_tiebreak,
            "multi_depth_depths": (
                list(self.multi_depth_depths) if self.multi_depth_depths is not None else None
            ),
            "multi_depth_weights": (
                list(self.multi_depth_weights) if self.multi_depth_weights is not None else None
            ),
        }


@dataclass(frozen=True)
class GenerationStats:
    """Nesil 0 ve 1..N nesilleri için kaydedilen nesil bazlı istatistikler."""

    generation: int
    best_fitness: float
    mean_fitness: float
    worst_fitness: float
    std_fitness: float
    best_mean_expanded_nodes: float
    mean_expanded_nodes: float
    best_chromosome: Chromosome
    best_so_far_fitness: float
    best_so_far_mean_expanded_nodes: float
    best_so_far_chromosome: Chromosome


@dataclass(frozen=True)
class ValidationComparison:
    """Evrimleşmiş ağırlıkların doğrulama (Validation) setinde DEFAULT_WEIGHTS ile karşılaştırması."""

    evolved_evaluation: FitnessEvaluation
    default_evaluation: FitnessEvaluation
    expanded_nodes_reduction: float
    reduction_percent: float
    improved_over_default: bool


@dataclass(frozen=True)
class GAResult:
    """Tek bir Genetik Algoritma çalıştırmasının tam çıktısı.

    Not:
        `history` uzunluğu `config.generations + 1` olur; Nesil 0 (başlangıç hibrit
        popülasyonu) ve ardından `1 .. config.generations` evrim nesillerini içerir.
        `best_chromosome` ve `best_train_evaluation`, `elitism_count == 0` olsa bile
        tüm nesiller boyunca şimdiye kadar bulunan en iyi bireyi (best-so-far) her zaman korur.
    """

    config: GAConfig
    seed: int
    best_chromosome: Chromosome
    best_weights: MoveOrderingWeights
    best_train_evaluation: FitnessEvaluation
    validation_comparison: ValidationComparison | None
    history: tuple[GenerationStats, ...]
    evaluator_stats: EvaluatorStats
    elapsed_time_sec: float


@dataclass(frozen=True)
class MultiSeedGAResult:
    """Yalnızca doğrulama (Validation) tabanlı seçimle birden fazla GA rastgele tohumu (seed) boyunca toplanan sonuçlar."""

    base_config: GAConfig
    seeds: tuple[int, ...]
    runs: tuple[GAResult, ...]
    best_run: GAResult
    selected_chromosome: Chromosome
    selected_weights: MoveOrderingWeights
    default_validation_evaluation: FitnessEvaluation
    validation_comparison: ValidationComparison
    val_fitness_mean: float
    val_fitness_std: float
    val_expanded_mean: float
    val_expanded_std: float
    train_expanded_mean: float
    train_expanded_std: float
    elapsed_time_sec: float


def _rank_key(ev: FitnessEvaluation, use_visited_tiebreak: bool) -> float | tuple[float, float]:
    # Eşitlik bozma (tie-breaking) etkinse ikincil uygunluk (-mean_visited_nodes) devreye girer
    if use_visited_tiebreak:
        return (ev.fitness, ev.secondary_fitness)
    return ev.fitness


def _evaluate_one_for_config(
    evaluator: FitnessEvaluator,
    chromosome: Chromosome,
    positions: Sequence[PositionSpec | ConnectFourGame],
    config: GAConfig,
    verify_best_move: bool,
) -> FitnessEvaluation:
    if config.multi_depth_depths is not None:
        return evaluator.evaluate_multi_depth(
            chromosome=chromosome,
            positions=positions,
            depths=config.multi_depth_depths,
            depth_weights=config.multi_depth_weights,
            verify_best_move=verify_best_move,
        )
    return evaluator.evaluate(
        chromosome=chromosome,
        positions=positions,
        depth=config.search_depth,
        verify_best_move=verify_best_move,
    )


def _evaluate_population_for_config(
    evaluator: FitnessEvaluator,
    population: Sequence[Chromosome],
    positions: Sequence[PositionSpec | ConnectFourGame],
    config: GAConfig,
    verify_best_move: bool,
) -> list[FitnessEvaluation]:
    if config.multi_depth_depths is not None:
        return evaluator.evaluate_population_multi_depth(
            population=population,
            positions=positions,
            depths=config.multi_depth_depths,
            depth_weights=config.multi_depth_weights,
            verify_best_move=verify_best_move,
        )
    return evaluator.evaluate_population(
        population=population,
        positions=positions,
        depth=config.search_depth,
        verify_best_move=verify_best_move,
    )


def _build_generation_stats(
    generation: int,
    evaluations: Sequence[FitnessEvaluation],
    best_so_far_eval: FitnessEvaluation,
    use_visited_tiebreak: bool = False,
) -> tuple[GenerationStats, FitnessEvaluation]:
    best_gen_eval = max(evaluations, key=lambda ev: _rank_key(ev, use_visited_tiebreak))
    worst_gen_eval = min(evaluations, key=lambda ev: _rank_key(ev, use_visited_tiebreak))
    fitnesses = [ev.fitness for ev in evaluations]
    expanded_means = [ev.mean_expanded_nodes for ev in evaluations]
    mean_fit, std_fit = _mean_and_std(fitnesses)
    mean_exp = sum(expanded_means) / len(expanded_means)

    updated_best_so_far = (
        best_gen_eval
        if _rank_key(best_gen_eval, use_visited_tiebreak) > _rank_key(best_so_far_eval, use_visited_tiebreak)
        else best_so_far_eval
    )

    stats = GenerationStats(
        generation=generation,
        best_fitness=best_gen_eval.fitness,
        mean_fitness=mean_fit,
        worst_fitness=worst_gen_eval.fitness,
        std_fitness=std_fit,
        best_mean_expanded_nodes=best_gen_eval.mean_expanded_nodes,
        mean_expanded_nodes=mean_exp,
        best_chromosome=best_gen_eval.chromosome,
        best_so_far_fitness=updated_best_so_far.fitness,
        best_so_far_mean_expanded_nodes=updated_best_so_far.mean_expanded_nodes,
        best_so_far_chromosome=updated_best_so_far.chromosome,
    )
    return stats, updated_best_so_far


def _compare_with_default_on_validation(
    evolved_chromosome: Chromosome,
    val_positions: Sequence[PositionSpec | ConnectFourGame],
    config: GAConfig,
    evaluator: FitnessEvaluator,
) -> ValidationComparison:
    default_chrom = Chromosome.from_weights(DEFAULT_WEIGHTS, bounds=config.bounds)
    evolved_eval = _evaluate_one_for_config(
        evaluator, evolved_chromosome, val_positions, config, verify_best_move=config.verify_best_move_final
    )
    default_eval = _evaluate_one_for_config(
        evaluator, default_chrom, val_positions, config, verify_best_move=config.verify_best_move_final
    )
    reduction = default_eval.mean_expanded_nodes - evolved_eval.mean_expanded_nodes
    reduction_pct = (
        (reduction / default_eval.mean_expanded_nodes) * 100.0
        if default_eval.mean_expanded_nodes > 0.0
        else 0.0
    )
    # Çok derinlikli modda normalize fitness, tek derinlikte doğrudan ortalama genişletilen düğüm karşılaştırılır
    improved = (
        evolved_eval.fitness > default_eval.fitness
        if config.multi_depth_depths is not None
        else evolved_eval.mean_expanded_nodes < default_eval.mean_expanded_nodes
    )
    return ValidationComparison(
        evolved_evaluation=evolved_eval,
        default_evaluation=default_eval,
        expanded_nodes_reduction=reduction,
        reduction_percent=reduction_pct,
        improved_over_default=improved,
    )


def run_ga(
    config: GAConfig,
    train_positions: Sequence[PositionSpec | ConnectFourGame],
    val_positions: Sequence[PositionSpec | ConnectFourGame] | None = None,
) -> GAResult:
    """Sabit nesil durdurma koşuluyla train_positions üzerinde Gerçek Kodlu Genetik Algoritmayı çalıştırır.

    Notlar:
        - `elitism_count == 0` olduğunda nesil düzeyindeki `best_fitness` değerinin
          nesiller boyunca azalmayan olması garanti edilmez; ancak `GAResult.best_chromosome`
          tüm nesiller boyunca şimdiye kadarki en iyi bireyi yine de korur.
        - `elitism_count == population_size` olduğunda yeni yavru üretilemeyeceği için
          bir uyarı (warning) verilir.
    """
    if not isinstance(config, GAConfig):
        raise TypeError(f"config must be a GAConfig instance, got {type(config).__name__}.")
    _assert_no_test_positions(train_positions, "train_positions")
    if val_positions is not None:
        _assert_no_test_positions(val_positions, "val_positions")

    if config.elitism_count == config.population_size:
        warnings.warn(
            "elitism_count equals population_size; no new offspring will be generated across generations.",
            UserWarning,
            stacklevel=2,
        )

    run_start = time.perf_counter()
    rng = random.Random(config.seed)
    evaluator = FitnessEvaluator(
        reference_algorithm=config.reference_algorithm,
        verify_best_move=config.verify_best_move_training,
    )

    population = initialize_population(
        population_size=config.population_size,
        rng=rng,
        bounds=config.bounds,
        derived_ratio=config.derived_ratio,
        perturbation_scale=config.perturbation_scale,
    )
    evaluations = _evaluate_population_for_config(
        evaluator=evaluator,
        population=population,
        positions=train_positions,
        config=config,
        verify_best_move=config.verify_best_move_training,
    )

    initial_best = max(evaluations, key=lambda ev: _rank_key(ev, config.use_visited_tiebreak))
    gen0_stats, best_so_far_eval = _build_generation_stats(
        0, evaluations, initial_best, use_visited_tiebreak=config.use_visited_tiebreak
    )
    history: list[GenerationStats] = [gen0_stats]

    for generation in range(1, config.generations + 1):
        fitnesses = [ev.fitness for ev in evaluations]
        secondary_fitnesses = (
            [ev.secondary_fitness for ev in evaluations] if config.use_visited_tiebreak else None
        )

        # Elitizm: en iyi elitism_count kromozomu değiştirmeden sonraki nesle aktar
        ranked_indices = sorted(
            range(len(population)),
            key=lambda idx: _rank_key(evaluations[idx], config.use_visited_tiebreak),
            reverse=True,
        )
        next_population: list[Chromosome] = [
            population[idx] for idx in ranked_indices[: config.elitism_count]
        ]

        # Kalan popülasyon yuvalarını seçilim, çaprazlama ve mutasyon ile doldur
        while len(next_population) < config.population_size:
            parent1 = tournament_selection(
                population, fitnesses, config.tournament_size, rng, secondary_fitnesses=secondary_fitnesses
            )
            parent2 = tournament_selection(
                population, fitnesses, config.tournament_size, rng, secondary_fitnesses=secondary_fitnesses
            )

            child1, child2 = arithmetic_crossover(
                parent1=parent1,
                parent2=parent2,
                crossover_rate=config.crossover_rate,
                rng=rng,
                bounds=config.bounds,
                per_gene_alpha=config.per_gene_alpha,
            )

            mutated1 = gaussian_mutation(
                chromosome=child1,
                mutation_rate=config.mutation_rate,
                rng=rng,
                mutation_scale=config.mutation_scale,
                bounds=config.bounds,
            )
            next_population.append(mutated1)

            if len(next_population) < config.population_size:
                mutated2 = gaussian_mutation(
                    chromosome=child2,
                    mutation_rate=config.mutation_rate,
                    rng=rng,
                    mutation_scale=config.mutation_scale,
                    bounds=config.bounds,
                )
                next_population.append(mutated2)

        population = next_population
        evaluations = _evaluate_population_for_config(
            evaluator=evaluator,
            population=population,
            positions=train_positions,
            config=config,
            verify_best_move=config.verify_best_move_training,
        )
        gen_stats, best_so_far_eval = _build_generation_stats(
            generation, evaluations, best_so_far_eval, use_visited_tiebreak=config.use_visited_tiebreak
        )
        history.append(gen_stats)

    best_chrom = best_so_far_eval.chromosome
    val_comparison: ValidationComparison | None = None
    if val_positions is not None:
        val_comparison = _compare_with_default_on_validation(
            evolved_chromosome=best_chrom,
            val_positions=val_positions,
            config=config,
            evaluator=evaluator,
        )

    elapsed = time.perf_counter() - run_start
    return GAResult(
        config=config,
        seed=config.seed,
        best_chromosome=best_chrom,
        best_weights=best_chrom.to_weights(),
        best_train_evaluation=best_so_far_eval,
        validation_comparison=val_comparison,
        history=tuple(history),
        evaluator_stats=evaluator.get_stats(),
        elapsed_time_sec=elapsed,
    )


def run_multi_seed_ga(
    base_config: GAConfig,
    seeds: Sequence[int],
    train_positions: Sequence[PositionSpec | ConnectFourGame],
    val_positions: Sequence[PositionSpec | ConnectFourGame],
) -> MultiSeedGAResult:
    """GA'yı birden fazla rastgele tohum (seed) ile çalıştırır ve nihai ağırlıkları yalnızca Validation üzerinden seçer."""
    if not isinstance(base_config, GAConfig):
        raise TypeError(f"base_config must be GAConfig, got {type(base_config).__name__}.")
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Sequence) or len(seeds) == 0:
        raise ValueError("seeds must be a non-empty sequence of integers.")
    valid_seeds = tuple(_validate_strict_int(s, f"seeds[{idx}]") for idx, s in enumerate(seeds))

    _assert_no_test_positions(train_positions, "train_positions")
    _assert_no_test_positions(val_positions, "val_positions")

    overall_start = time.perf_counter()
    runs: list[GAResult] = []
    for seed in valid_seeds:
        seed_config = replace(base_config, seed=seed)
        runs.append(run_ga(seed_config, train_positions=train_positions, val_positions=val_positions))

    # Öncelikle doğrulama skoru, eşitlik durumunda eğitim skoru ile en iyi tohum seçilir
    best_run = max(
        runs,
        key=lambda r: (
            _rank_key(r.validation_comparison.evolved_evaluation, base_config.use_visited_tiebreak),  # type: ignore[union-attr]
            _rank_key(r.best_train_evaluation, base_config.use_visited_tiebreak),
        ),
    )
    assert best_run.validation_comparison is not None

    val_fitnesses = [r.validation_comparison.evolved_evaluation.fitness for r in runs]  # type: ignore[union-attr]
    val_expanded = [r.validation_comparison.evolved_evaluation.mean_expanded_nodes for r in runs]  # type: ignore[union-attr]
    train_expanded = [r.best_train_evaluation.mean_expanded_nodes for r in runs]

    val_fit_mean, val_fit_std = _mean_and_std(val_fitnesses)
    val_exp_mean, val_exp_std = _mean_and_std(val_expanded)
    train_exp_mean, train_exp_std = _mean_and_std(train_expanded)

    elapsed = time.perf_counter() - overall_start
    return MultiSeedGAResult(
        base_config=base_config,
        seeds=valid_seeds,
        runs=tuple(runs),
        best_run=best_run,
        selected_chromosome=best_run.best_chromosome,
        selected_weights=best_run.best_weights,
        default_validation_evaluation=best_run.validation_comparison.default_evaluation,
        validation_comparison=best_run.validation_comparison,
        val_fitness_mean=val_fit_mean,
        val_fitness_std=val_fit_std,
        val_expanded_mean=val_exp_mean,
        val_expanded_std=val_exp_std,
        train_expanded_mean=train_exp_mean,
        train_expanded_std=train_exp_std,
        elapsed_time_sec=elapsed,
    )


def save_weights(weights: MoveOrderingWeights, path: str | Path) -> Path:
    """MoveOrderingWeights ağırlıklarını Member 4 tarafından tekrarlanabilir kullanım için JSON'a kaydeder."""
    if not isinstance(weights, MoveOrderingWeights):
        raise TypeError(f"weights must be MoveOrderingWeights, got {type(weights).__name__}.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "weights_vector": list(weights.to_vector()),
        "weights_named": asdict(weights),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_weights(path: str | Path) -> MoveOrderingWeights:
    """MoveOrderingWeights ağırlıklarını bir JSON dosyasından yükler ve doğrular."""
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "weights_vector" not in raw:
        raise ValueError("Invalid weights JSON format: missing 'weights_vector'.")
    return MoveOrderingWeights.from_vector(raw["weights_vector"])


def _ga_result_to_dict(result: GAResult) -> dict[str, Any]:
    val_comp_dict: dict[str, Any] | None = None
    if result.validation_comparison is not None:
        vc = result.validation_comparison
        val_comp_dict = {
            "evolved_fitness": vc.evolved_evaluation.fitness,
            "evolved_mean_expanded_nodes": vc.evolved_evaluation.mean_expanded_nodes,
            "default_fitness": vc.default_evaluation.fitness,
            "default_mean_expanded_nodes": vc.default_evaluation.mean_expanded_nodes,
            "expanded_nodes_reduction": vc.expanded_nodes_reduction,
            "reduction_percent": vc.reduction_percent,
            "improved_over_default": vc.improved_over_default,
            "verified_best_move": vc.evolved_evaluation.verified_best_move,
            "reference_algorithm": vc.evolved_evaluation.reference_algorithm,
        }

    return {
        "config": result.config.to_dict(),
        "seed": result.seed,
        "best_chromosome": list(result.best_chromosome.to_vector()),
        "best_weights": asdict(result.best_weights),
        "best_train_evaluation": {
            "fitness": result.best_train_evaluation.fitness,
            "mean_expanded_nodes": result.best_train_evaluation.mean_expanded_nodes,
            "total_expanded_nodes": result.best_train_evaluation.total_expanded_nodes,
            "mean_visited_nodes": result.best_train_evaluation.mean_visited_nodes,
            "mean_evaluated_nodes": result.best_train_evaluation.mean_evaluated_nodes,
            "mean_cutoffs": result.best_train_evaluation.mean_cutoffs,
            "depth": result.best_train_evaluation.depth,
            "num_positions": result.best_train_evaluation.num_positions,
            "reference_algorithm": result.best_train_evaluation.reference_algorithm,
        },
        "validation_comparison": val_comp_dict,
        "history": [
            {
                "generation": g.generation,
                "best_fitness": g.best_fitness,
                "mean_fitness": g.mean_fitness,
                "worst_fitness": g.worst_fitness,
                "std_fitness": g.std_fitness,
                "best_mean_expanded_nodes": g.best_mean_expanded_nodes,
                "mean_expanded_nodes": g.mean_expanded_nodes,
                "best_chromosome": list(g.best_chromosome.to_vector()),
                "best_so_far_fitness": g.best_so_far_fitness,
                "best_so_far_mean_expanded_nodes": g.best_so_far_mean_expanded_nodes,
                "best_so_far_chromosome": list(g.best_so_far_chromosome.to_vector()),
            }
            for g in result.history
        ],
        "evaluator_stats": asdict(result.evaluator_stats),
        "elapsed_time_sec": result.elapsed_time_sec,
    }


def save_ga_result(result: GAResult, path: str | Path) -> Path:
    """Bir GAResult nesnesini (yapılandırma, tohum, ağırlıklar, geçmiş ve istatistikler) JSON'a kaydeder."""
    if not isinstance(result, GAResult):
        raise TypeError(f"result must be GAResult, got {type(result).__name__}.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_ga_result_to_dict(result), indent=2), encoding="utf-8")
    return target


def save_multi_seed_result(result: MultiSeedGAResult, path: str | Path) -> Path:
    """MultiSeedGAResult nesnesini (tüm tohum çalıştırmaları, seçilen ağırlıklar ve doğrulama istatistikleri) JSON'a kaydeder."""
    if not isinstance(result, MultiSeedGAResult):
        raise TypeError(f"result must be MultiSeedGAResult, got {type(result).__name__}.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_config": result.base_config.to_dict(),
        "seeds": list(result.seeds),
        "best_seed": result.best_run.seed,
        "selected_chromosome": list(result.selected_chromosome.to_vector()),
        "selected_weights": asdict(result.selected_weights),
        "validation_summary": {
            "val_fitness_mean": result.val_fitness_mean,
            "val_fitness_std": result.val_fitness_std,
            "val_expanded_mean": result.val_expanded_mean,
            "val_expanded_std": result.val_expanded_std,
            "train_expanded_mean": result.train_expanded_mean,
            "train_expanded_std": result.train_expanded_std,
            "default_val_mean_expanded_nodes": result.default_validation_evaluation.mean_expanded_nodes,
            "selected_val_mean_expanded_nodes": result.validation_comparison.evolved_evaluation.mean_expanded_nodes,
            "expanded_nodes_reduction": result.validation_comparison.expanded_nodes_reduction,
            "reduction_percent": result.validation_comparison.reduction_percent,
            "improved_over_default": result.validation_comparison.improved_over_default,
        },
        "runs": [_ga_result_to_dict(r) for r in result.runs],
        "elapsed_time_sec": result.elapsed_time_sec,
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target
