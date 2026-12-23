"""Genetik operatörler: Turnuva Seçilimi (Tournament Selection), Aritmetik Çaprazlama (Arithmetic Crossover) ve Gen Bazlı Gauss Mutasyonu."""

from __future__ import annotations

import random
from collections.abc import Sequence

from src.search import VECTOR_LENGTH

from .chromosome import (
    DEFAULT_GENE_BOUNDS,
    Chromosome,
    GeneBound,
    _validate_finite_number,
    _validate_positive_int,
    _validate_rng,
    clamp_genes,
    validate_bounds,
)


def _validate_probability(value: object, label: str) -> float:
    prob = _validate_finite_number(value, label)
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"{label} must be within [0.0, 1.0], got {prob}.")
    return prob


def _validate_chromosome_within_bounds(
    chromosome: object,
    bounds: tuple[GeneBound, ...],
    label: str = "chromosome",
) -> Chromosome:
    if not isinstance(chromosome, Chromosome):
        raise TypeError(f"{label} must be a Chromosome instance, got {type(chromosome).__name__}.")
    for idx, bound in enumerate(bounds):
        gene = chromosome.genes[idx]
        if not bound.contains(gene):
            raise ValueError(
                f"{label}.genes[{idx}] ({bound.name}={gene}) is outside bounds [{bound.lower}, {bound.upper}]."
            )
    return chromosome


def _resolve_mutation_scales(
    mutation_scale: float | Sequence[float],
) -> tuple[float, ...]:
    if isinstance(mutation_scale, (str, bytes)):
        raise ValueError(f"mutation_scale must be a non-negative number or length-7 sequence, got {mutation_scale!r}.")

    if isinstance(mutation_scale, Sequence):
        if len(mutation_scale) != VECTOR_LENGTH:
            raise ValueError(
                f"mutation_scale sequence must have length {VECTOR_LENGTH}, got {len(mutation_scale)}."
            )
        scales: list[float] = []
        for idx, item in enumerate(mutation_scale):
            val = _validate_finite_number(item, f"mutation_scale[{idx}]")
            if val < 0.0:
                raise ValueError(f"mutation_scale[{idx}] must be >= 0.0, got {val}.")
            scales.append(val)
        return tuple(scales)

    single = _validate_finite_number(mutation_scale, "mutation_scale")
    if single < 0.0:
        raise ValueError(f"mutation_scale must be >= 0.0, got {single}.")
    return (single,) * VECTOR_LENGTH


def tournament_selection(
    population: Sequence[Chromosome],
    fitnesses: Sequence[float],
    tournament_size: int,
    rng: random.Random,
    secondary_fitnesses: Sequence[float] | None = None,
) -> Chromosome:
    """Yerine koymadan (without replacement) turnuva seçilimi ile bir ebeveyn seçer.

    Eşitlik bozma (tie-breaking) politikası:
        `secondary_fitnesses` sağlanmışsa, birincil `fitnesses` değerindeki tam eşitlikler
        önce daha yüksek `secondary_fitnesses` (ör. `-mean_visited_nodes`) ile bozulur.
        Kalan eşitlikler, tam tekrarlanabilirliği korumak için `rng.sample(...)` ile ilk
        çekilen aday lehine deterministik olarak bozulur.
    """
    valid_rng = _validate_rng(rng)
    if isinstance(population, (str, bytes)) or not isinstance(population, Sequence) or len(population) == 0:
        raise ValueError("population must be a non-empty sequence of Chromosome instances.")
    if isinstance(fitnesses, (str, bytes)) or not isinstance(fitnesses, Sequence):
        raise ValueError("fitnesses must be a sequence of finite numbers.")
    if len(population) != len(fitnesses):
        raise ValueError(
            f"population length ({len(population)}) must match fitnesses length ({len(fitnesses)})."
        )

    for idx, chrom in enumerate(population):
        if not isinstance(chrom, Chromosome):
            raise TypeError(f"population[{idx}] must be a Chromosome instance, got {type(chrom).__name__}.")

    valid_fitnesses = [_validate_finite_number(val, f"fitnesses[{idx}]") for idx, val in enumerate(fitnesses)]
    valid_secondary: list[float] | None = None
    if secondary_fitnesses is not None:
        if isinstance(secondary_fitnesses, (str, bytes)) or not isinstance(secondary_fitnesses, Sequence):
            raise ValueError("secondary_fitnesses must be a sequence of finite numbers.")
        if len(secondary_fitnesses) != len(population):
            raise ValueError(
                f"secondary_fitnesses length ({len(secondary_fitnesses)}) must match population length ({len(population)})."
            )
        valid_secondary = [
            _validate_finite_number(val, f"secondary_fitnesses[{idx}]")
            for idx, val in enumerate(secondary_fitnesses)
        ]

    valid_size = _validate_positive_int(tournament_size, "tournament_size")
    if valid_size > len(population):
        raise ValueError(
            f"tournament_size ({valid_size}) cannot exceed population size ({len(population)})."
        )

    # Python'un max() fonksiyonu eşitliklerde ilk gelen adayı koruduğu için deterministik eşitlik bozma sağlanır
    candidate_indices = valid_rng.sample(range(len(population)), valid_size)
    if valid_secondary is None:
        winner_idx = max(candidate_indices, key=lambda idx: valid_fitnesses[idx])
    else:
        winner_idx = max(candidate_indices, key=lambda idx: (valid_fitnesses[idx], valid_secondary[idx]))
    return population[winner_idx]


def arithmetic_crossover(
    parent1: Chromosome,
    parent2: Chromosome,
    crossover_rate: float,
    rng: random.Random,
    bounds: Sequence[GeneBound] = DEFAULT_GENE_BOUNDS,
    per_gene_alpha: bool = False,
) -> tuple[Chromosome, Chromosome]:
    """İki ebeveyn kromozom arasında tüm vektör veya gen bazlı aritmetik çaprazlama uygular."""
    valid_rng = _validate_rng(rng)
    valid_bounds = validate_bounds(bounds)
    valid_p1 = _validate_chromosome_within_bounds(parent1, valid_bounds, "parent1")
    valid_p2 = _validate_chromosome_within_bounds(parent2, valid_bounds, "parent2")
    valid_rate = _validate_probability(crossover_rate, "crossover_rate")
    if not isinstance(per_gene_alpha, bool):
        raise ValueError(f"per_gene_alpha must be a bool, got {per_gene_alpha!r}.")

    # Çaprazlama gerçekleşmezse ebeveynler doğrudan kopyalanarak aktarılır
    if valid_rng.random() >= valid_rate:
        return (
            Chromosome(genes=valid_p1.genes, bounds=valid_bounds),
            Chromosome(genes=valid_p2.genes, bounds=valid_bounds),
        )

    child1_raw: list[float] = []
    child2_raw: list[float] = []
    shared_alpha = None if per_gene_alpha else valid_rng.uniform(0.0, 1.0)

    # Tüm genler için tek alpha (whole) veya her gen için bağımsız alpha ile dışbükey birleşim hesaplanır
    for idx in range(VECTOR_LENGTH):
        alpha = valid_rng.uniform(0.0, 1.0) if shared_alpha is None else shared_alpha
        g1 = valid_p1.genes[idx]
        g2 = valid_p2.genes[idx]
        child1_raw.append(alpha * g1 + (1.0 - alpha) * g2)
        child2_raw.append((1.0 - alpha) * g1 + alpha * g2)

    child1_clamped = clamp_genes(child1_raw, bounds=valid_bounds)
    child2_clamped = clamp_genes(child2_raw, bounds=valid_bounds)
    return (
        Chromosome(genes=child1_clamped, bounds=valid_bounds),
        Chromosome(genes=child2_clamped, bounds=valid_bounds),
    )


def gaussian_mutation(
    chromosome: Chromosome,
    mutation_rate: float,
    rng: random.Random,
    mutation_scale: float | Sequence[float] = 0.1,
    bounds: Sequence[GeneBound] = DEFAULT_GENE_BOUNDS,
) -> Chromosome:
    """Her genin sınır genişliğine göre ölçeklenmiş gen bazlı Gauss mutasyonu uygular ve değerleri sınırlara kırpar."""
    valid_rng = _validate_rng(rng)
    valid_bounds = validate_bounds(bounds)
    valid_chrom = _validate_chromosome_within_bounds(chromosome, valid_bounds, "chromosome")
    valid_rate = _validate_probability(mutation_rate, "mutation_rate")
    scales = _resolve_mutation_scales(mutation_scale)

    mutated: list[float] = []
    for idx, bound in enumerate(valid_bounds):
        gene = valid_chrom.genes[idx]
        if valid_rng.random() < valid_rate:
            # Mutasyon standart sapması genin [lower, upper] aralığı ile orantılıdır
            sigma = scales[idx] * bound.span
            if sigma > 0.0:
                gene = bound.clamp(gene + valid_rng.gauss(0.0, sigma))
        mutated.append(gene)

    return Chromosome(genes=tuple(mutated), bounds=valid_bounds)
