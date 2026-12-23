"""Kromozom temsili, gene özgü sınırlar ve hibrit popülasyon başlatma."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

from src.search import DEFAULT_WEIGHTS, VECTOR_LENGTH, MoveOrderingWeights

GENE_NAMES: Final[tuple[str, ...]] = (
    "w_win",
    "w_block",
    "w_center",
    "w_three",
    "w_two",
    "w_opp_two",
    "w_gift_penalty",
)


def _validate_finite_number(value: object, label: str = "value") -> float:
    """float'a dönüştürmeden önce int/float değerini doğrular (bool, NaN ve Inf hariç)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real int or float (bool is not allowed), got {value!r}.")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite (NaN/Inf are not allowed), got {value!r}.")
    return float(value)


def _validate_positive_int(value: object, label: str = "value") -> int:
    """bool hariç, >= 1 olan katı pozitif tam sayıyı doğrular."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer >= 1, got {value!r}.")
    return value


def _validate_rng(rng: object) -> random.Random:
    if not isinstance(rng, random.Random):
        raise TypeError(f"rng must be an instance of random.Random, got {type(rng).__name__}.")
    return rng


@dataclass(frozen=True)
class GeneBound:
    """Tek bir kromozom geni için kapsayıcı sayısal sınırlar [lower, upper]."""

    name: str
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Gene name must be a non-empty string, got {self.name!r}.")
        low = _validate_finite_number(self.lower, f"{self.name}.lower")
        high = _validate_finite_number(self.upper, f"{self.name}.upper")
        if low > high:
            raise ValueError(f"Lower bound ({low}) cannot exceed upper bound ({high}) for '{self.name}'.")
        object.__setattr__(self, "lower", low)
        object.__setattr__(self, "upper", high)

    @property
    def span(self) -> float:
        return self.upper - self.lower

    def contains(self, value: object) -> bool:
        num = _validate_finite_number(value, self.name)
        return self.lower <= num <= self.upper

    def clamp(self, value: object) -> float:
        num = _validate_finite_number(value, self.name)
        if num < self.lower:
            return self.lower
        if num > self.upper:
            return self.upper
        return num


# w_gift_penalty ceza ağırlığı olduğu için [-5000, 0] aralığında negatif tanımlanır
DEFAULT_GENE_BOUNDS: Final[tuple[GeneBound, ...]] = (
    GeneBound("w_win", 0.0, 20_000.0),
    GeneBound("w_block", 0.0, 15_000.0),
    GeneBound("w_center", 0.0, 100.0),
    GeneBound("w_three", 0.0, 500.0),
    GeneBound("w_two", 0.0, 200.0),
    GeneBound("w_opp_two", 0.0, 200.0),
    GeneBound("w_gift_penalty", -5_000.0, 0.0),
)


def build_gene_bounds(ranges: Sequence[tuple[float, float]]) -> tuple[GeneBound, ...]:
    """7 adet (lower, upper) çiftinden doğrulanmış GeneBound demeti oluşturur."""
    if isinstance(ranges, (str, bytes)) or not isinstance(ranges, Sequence):
        raise ValueError("ranges must be a sequence of 7 (lower, upper) pairs.")
    if len(ranges) != VECTOR_LENGTH:
        raise ValueError(f"ranges must contain exactly {VECTOR_LENGTH} pairs, got {len(ranges)}.")

    built: list[GeneBound] = []
    for idx, pair in enumerate(ranges):
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError(f"Bound at index {idx} must be a (lower, upper) pair, got {pair!r}.")
        built.append(GeneBound(GENE_NAMES[idx], pair[0], pair[1]))
    return tuple(built)


def validate_bounds(bounds: object) -> tuple[GeneBound, ...]:
    """bounds'un tam olarak VECTOR_LENGTH adet GeneBound nesnesinden oluşan bir dizi olduğunu doğrular."""
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        raise ValueError(f"bounds must be a sequence of {VECTOR_LENGTH} GeneBound items.")
    if len(bounds) != VECTOR_LENGTH:
        raise ValueError(f"bounds must contain exactly {VECTOR_LENGTH} items, got {len(bounds)}.")

    validated: list[GeneBound] = []
    for idx, item in enumerate(bounds):
        if not isinstance(item, GeneBound):
            raise ValueError(f"bounds[{idx}] must be a GeneBound instance, got {type(item).__name__}.")
        validated.append(item)
    return tuple(validated)


def clamp_genes(
    values: Sequence[float],
    bounds: Sequence[GeneBound] = DEFAULT_GENE_BOUNDS,
) -> tuple[float, ...]:
    """7 genlik vektörü doğrular ve verilen gene özgü sınırlara kırpar (clamp)."""
    valid_bounds = validate_bounds(bounds)
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"Gene vector must be a sequence of {VECTOR_LENGTH} numbers.")
    if len(values) != VECTOR_LENGTH:
        raise ValueError(f"Gene vector must contain exactly {VECTOR_LENGTH} elements, got {len(values)}.")

    return tuple(valid_bounds[idx].clamp(values[idx]) for idx in range(VECTOR_LENGTH))


@dataclass(frozen=True)
class Chromosome:
    """Hamle Sıralama (Move Ordering) ağırlıkları için değişmez 7 genli gerçek kodlu kromozom."""

    genes: tuple[float, ...]
    bounds: tuple[GeneBound, ...] = field(default=DEFAULT_GENE_BOUNDS, repr=False, compare=False)

    def __post_init__(self) -> None:
        valid_bounds = validate_bounds(self.bounds)
        if isinstance(self.genes, (str, bytes)) or not isinstance(self.genes, Sequence):
            raise ValueError(f"genes must be a sequence of {VECTOR_LENGTH} numbers.")
        if len(self.genes) != VECTOR_LENGTH:
            raise ValueError(f"genes must contain exactly {VECTOR_LENGTH} elements, got {len(self.genes)}.")

        parsed: list[float] = []
        for idx, raw_val in enumerate(self.genes):
            bound = valid_bounds[idx]
            num = _validate_finite_number(raw_val, f"genes[{idx}] ({bound.name})")
            if not bound.contains(num):
                raise ValueError(
                    f"Gene '{bound.name}' at index {idx} ({num}) is outside bounds [{bound.lower}, {bound.upper}]."
                )
            parsed.append(num)

        object.__setattr__(self, "genes", tuple(parsed))
        object.__setattr__(self, "bounds", valid_bounds)

    def __len__(self) -> int:
        return VECTOR_LENGTH

    def __getitem__(self, index: int) -> float:
        return self.genes[index]

    @classmethod
    def from_vector(
        cls,
        values: Sequence[float],
        bounds: Sequence[GeneBound] = DEFAULT_GENE_BOUNDS,
    ) -> Chromosome:
        """Değerleri sınırlara göre doğruladıktan sonra bir Chromosome oluşturur."""
        valid_bounds = validate_bounds(bounds)
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise ValueError(f"Gene vector must be a sequence of {VECTOR_LENGTH} numbers.")
        return cls(genes=tuple(values), bounds=valid_bounds)

    @classmethod
    def from_weights(
        cls,
        weights: MoveOrderingWeights,
        bounds: Sequence[GeneBound] = DEFAULT_GENE_BOUNDS,
    ) -> Chromosome:
        """MoveOrderingWeights nesnesini değerleri değiştirmeden doğrulanmış bir Chromosome'a dönüştürür."""
        if not isinstance(weights, MoveOrderingWeights):
            raise ValueError(f"weights must be MoveOrderingWeights, got {type(weights).__name__}.")
        return cls.from_vector(weights.to_vector(), bounds=bounds)

    def to_weights(self) -> MoveOrderingWeights:
        """Bu kromozomu SearchEngine için MoveOrderingWeights nesnesine dönüştürür."""
        return MoveOrderingWeights.from_vector(self.genes)

    def to_vector(self) -> tuple[float, ...]:
        """Tam 7-float gen demetini döndürür (birebir önbellek anahtarı olarak uygundur)."""
        return self.genes


def create_random_chromosome(
    rng: random.Random,
    bounds: Sequence[GeneBound] = DEFAULT_GENE_BOUNDS,
) -> Chromosome:
    """Her genin kendi sınırları içinde tekdüze (uniform) örnekleme yaparak bir kromozom üretir."""
    valid_rng = _validate_rng(rng)
    valid_bounds = validate_bounds(bounds)
    genes = tuple(valid_rng.uniform(bound.lower, bound.upper) for bound in valid_bounds)
    return Chromosome(genes=genes, bounds=valid_bounds)


def create_perturbed_chromosome(
    base_weights: MoveOrderingWeights,
    rng: random.Random,
    bounds: Sequence[GeneBound] = DEFAULT_GENE_BOUNDS,
    perturbation_scale: float = 0.15,
) -> Chromosome:
    """base_weights etrafında gen bazlı Gauss pertürbasyonu uygulayarak bir kromozom oluşturur."""
    if not isinstance(base_weights, MoveOrderingWeights):
        raise ValueError(f"base_weights must be MoveOrderingWeights, got {type(base_weights).__name__}.")
    valid_rng = _validate_rng(rng)
    valid_bounds = validate_bounds(bounds)
    valid_scale = _validate_finite_number(perturbation_scale, "perturbation_scale")
    if valid_scale < 0.0:
        raise ValueError(f"perturbation_scale must be >= 0.0, got {valid_scale}.")

    base_vec = base_weights.to_vector()
    perturbed: list[float] = []
    for idx, bound in enumerate(valid_bounds):
        # Standart sapma her genin kendi aralık genişliğine göre ölçeklenir
        sigma = valid_scale * bound.span
        candidate = base_vec[idx] if sigma == 0.0 else base_vec[idx] + valid_rng.gauss(0.0, sigma)
        perturbed.append(bound.clamp(candidate))

    return Chromosome(genes=tuple(perturbed), bounds=valid_bounds)


def initialize_population(
    population_size: int,
    rng: random.Random,
    bounds: Sequence[GeneBound] = DEFAULT_GENE_BOUNDS,
    derived_ratio: float = 0.4,
    perturbation_scale: float = 0.15,
    base_weights: MoveOrderingWeights = DEFAULT_WEIGHTS,
) -> list[Chromosome]:
    """Hibrit başlangıç popülasyonu oluşturur: birebir base_weights, türetilmiş pertürbasyonlar ve rastgele kromozomlar."""
    valid_size = _validate_positive_int(population_size, "population_size")
    valid_rng = _validate_rng(rng)
    valid_bounds = validate_bounds(bounds)

    valid_ratio = _validate_finite_number(derived_ratio, "derived_ratio")
    if not (0.0 <= valid_ratio <= 1.0):
        raise ValueError(f"derived_ratio must be within [0.0, 1.0], got {valid_ratio}.")

    valid_scale = _validate_finite_number(perturbation_scale, "perturbation_scale")
    if valid_scale < 0.0:
        raise ValueError(f"perturbation_scale must be >= 0.0, got {valid_scale}.")

    # İlk birey her zaman temel ağırlıkları (base_weights) korur; kalanlar türetilmiş ve rastgele olarak paylaştırılır
    base_chromosome = Chromosome.from_weights(base_weights, bounds=valid_bounds)
    population: list[Chromosome] = [base_chromosome]

    remaining = valid_size - 1
    derived_count = round(remaining * valid_ratio)
    random_count = remaining - derived_count

    for _ in range(derived_count):
        population.append(
            create_perturbed_chromosome(
                base_weights=base_weights,
                rng=valid_rng,
                bounds=valid_bounds,
                perturbation_scale=valid_scale,
            )
        )

    for _ in range(random_count):
        population.append(create_random_chromosome(rng=valid_rng, bounds=valid_bounds))

    return population
