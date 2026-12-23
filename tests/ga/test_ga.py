"""Aşama 8 Genetik Algoritma için birim testleri."""

from __future__ import annotations

import ast
import json
import math
import random
from pathlib import Path

import pytest

import src.ga as ga_pkg

from src.game import COLS, PLAYER_1, PLAYER_2, ConnectFourGame
from src.ga import (
    DEFAULT_GENE_BOUNDS,
    DEFAULT_PHASE_RANGES,
    GENE_NAMES,
    MAX_NON_TERMINAL_PLY,
    Chromosome,
    EvaluatorStats,
    FitnessEvaluation,
    FitnessEvaluator,
    GAConfig,
    GAResult,
    GeneBound,
    GenerationStats,
    MultiSeedGAResult,
    PositionDataset,
    PositionSpec,
    ValidationComparison,
    arithmetic_crossover,
    build_gene_bounds,
    canonical_board_key,
    clamp_genes,
    create_perturbed_chromosome,
    create_random_chromosome,
    evaluate_chromosome,
    evaluate_cross_depth_seeds,
    evaluate_weights_comparison_on_positions,
    find_tactically_diverse_dataset,
    gaussian_mutation,
    generate_dataset,
    has_full_tactical_and_phase_coverage,
    initialize_population,
    load_dataset,
    load_weights,
    measure_single_eval_cost,
    replay_demo_log_comparison,
    run_ga,
    run_multi_seed_ga,
    run_stage_8d_optimization,
    run_step_8a_pilot,
    run_step_8c_final_evaluation,
    run_timing_pilot_at_depth,
    run_tuning_experiment,
    save_dataset,
    save_ga_result,
    save_multi_seed_result,
    save_weights,
    select_best_tuning_entry,
    tournament_selection,
    validate_bounds,
    build_stage_8d_dataset,
    extract_canonical_keys_from_dataset,
)
from src.search import (
    DEFAULT_WEIGHTS,
    VECTOR_LENGTH,
    MoveOrderingWeights,
    SearchResult,
    alphabeta_search,
    create_weighted_orderer,
    evaluate_board,
    minimax_search,
)


def test_default_gene_bounds_match_seven_weights_and_contain_defaults() -> None:
    assert len(DEFAULT_GENE_BOUNDS) == VECTOR_LENGTH == 7
    assert tuple(bound.name for bound in DEFAULT_GENE_BOUNDS) == GENE_NAMES

    default_vec = DEFAULT_WEIGHTS.to_vector()
    for bound, val in zip(DEFAULT_GENE_BOUNDS, default_vec):
        assert bound.contains(val) is True


def test_chromosome_roundtrip_hashability_and_exact_tuple() -> None:
    chrom = Chromosome.from_weights(DEFAULT_WEIGHTS)
    assert len(chrom) == VECTOR_LENGTH
    assert chrom.to_vector() == DEFAULT_WEIGHTS.to_vector()
    assert chrom.to_weights() == DEFAULT_WEIGHTS
    assert all(isinstance(gene, float) for gene in chrom.genes)
    assert chrom[0] == DEFAULT_WEIGHTS.w_win
    assert chrom[6] == DEFAULT_WEIGHTS.w_gift_penalty

    # Gelecekteki Fitness Cache anahtarları için tam tuple ve hashlenebilirlik kontrolü
    chrom_copy = Chromosome.from_vector(list(DEFAULT_WEIGHTS.to_vector()))
    assert chrom == chrom_copy
    assert hash(chrom) == hash(chrom_copy)
    cache = {chrom.to_vector(): -42.0}
    assert cache[chrom_copy.to_vector()] == -42.0

    # Özel MoveOrderingWeights gidiş-dönüş (roundtrip) kontrolü
    custom_weights = MoveOrderingWeights(5000.0, 2500.0, 5.0, 40.0, 10.0, 12.0, -250.0)
    custom_chrom = Chromosome.from_weights(custom_weights)
    assert custom_chrom.to_weights() == custom_weights


@pytest.mark.parametrize(
    "bad_value",
    [True, False, math.nan, math.inf, -math.inf, "10.0", None, [1.0]],
)
def test_chromosome_and_bounds_reject_bool_nan_inf_and_invalid_types(bad_value: object) -> None:
    valid = list(DEFAULT_WEIGHTS.to_vector())
    bad_vec = valid.copy()
    bad_vec[2] = bad_value  # type: ignore[assignment]

    with pytest.raises(ValueError):
        Chromosome.from_vector(bad_vec)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        clamp_genes(bad_vec)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        GeneBound("w_center", bad_value, 100.0)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        GeneBound("w_center", 0.0, bad_value)  # type: ignore[arg-type]


def test_chromosome_rejects_wrong_length_and_out_of_bounds_values() -> None:
    with pytest.raises(ValueError):
        Chromosome.from_vector([1.0] * 6)
    with pytest.raises(ValueError):
        Chromosome.from_vector([1.0] * 8)
    with pytest.raises(ValueError):
        Chromosome.from_vector("1234567")  # type: ignore[arg-type]

    too_high = list(DEFAULT_WEIGHTS.to_vector())
    too_high[0] = DEFAULT_GENE_BOUNDS[0].upper + 1.0
    with pytest.raises(ValueError):
        Chromosome.from_vector(too_high)

    positive_gift = list(DEFAULT_WEIGHTS.to_vector())
    positive_gift[6] = 10.0
    with pytest.raises(ValueError):
        Chromosome.from_vector(positive_gift)


def test_custom_gene_bounds_validation_and_clamping() -> None:
    with pytest.raises(ValueError):
        GeneBound("w_win", 100.0, 50.0)
    with pytest.raises(ValueError):
        GeneBound("   ", 0.0, 10.0)
    with pytest.raises(ValueError):
        validate_bounds(DEFAULT_GENE_BOUNDS[:-1])

    custom_bounds = build_gene_bounds(
        [
            (5_000.0, 15_000.0),
            (2_000.0, 8_000.0),
            (1.0, 50.0),
            (20.0, 200.0),
            (5.0, 50.0),
            (5.0, 50.0),
            (-1_000.0, -100.0),
        ]
    )
    raw = [25_000.0, 1_000.0, 0.0, 100.0, 60.0, 10.0, 50.0]
    clamped = clamp_genes(raw, bounds=custom_bounds)
    assert clamped == (15_000.0, 2_000.0, 1.0, 100.0, 50.0, 10.0, -100.0)

    chrom = Chromosome.from_vector(clamped, bounds=custom_bounds)
    assert chrom.to_vector() == clamped


def test_random_and_perturbed_chromosomes_stay_within_bounds_and_are_deterministic() -> None:
    rng1 = random.Random(42)
    rng2 = random.Random(42)

    rand1 = create_random_chromosome(rng1)
    rand2 = create_random_chromosome(rng2)
    assert rand1 == rand2
    for bound, val in zip(DEFAULT_GENE_BOUNDS, rand1.genes):
        assert bound.contains(val)

    pert1 = create_perturbed_chromosome(DEFAULT_WEIGHTS, rng1, perturbation_scale=0.2)
    pert2 = create_perturbed_chromosome(DEFAULT_WEIGHTS, rng2, perturbation_scale=0.2)
    assert pert1 == pert2
    for bound, val in zip(DEFAULT_GENE_BOUNDS, pert1.genes):
        assert bound.contains(val)

    # Sıfır pertürbasyon ölçeği temel ağırlıkları birebir korur
    zero_pert = create_perturbed_chromosome(DEFAULT_WEIGHTS, rng1, perturbation_scale=0.0)
    assert zero_pert.to_weights() == DEFAULT_WEIGHTS


def test_hybrid_initialization_includes_exact_default_weights_and_respects_config() -> None:
    pop_size = 11
    pop = initialize_population(
        population_size=pop_size,
        rng=random.Random(123),
        bounds=DEFAULT_GENE_BOUNDS,
        derived_ratio=0.4,
        perturbation_scale=0.1,
    )

    assert len(pop) == pop_size
    # İlk birey değiştirilmemiş birebir DEFAULT_WEIGHTS olmalıdır
    assert pop[0].to_weights() == DEFAULT_WEIGHTS
    assert pop[0].to_vector() == DEFAULT_WEIGHTS.to_vector()

    for chrom in pop:
        assert isinstance(chrom, Chromosome)
        for bound, val in zip(DEFAULT_GENE_BOUNDS, chrom.genes):
            assert bound.contains(val)

    # Boyut 1 yalnızca değiştirilmemiş DEFAULT_WEIGHTS döndürür
    pop_one = initialize_population(population_size=1, rng=random.Random(123))
    assert len(pop_one) == 1
    assert pop_one[0].to_weights() == DEFAULT_WEIGHTS

    # Aynı seed değerleri arasında determinizm kontrolü
    pop_repeat = initialize_population(
        population_size=pop_size,
        rng=random.Random(123),
        bounds=DEFAULT_GENE_BOUNDS,
        derived_ratio=0.4,
        perturbation_scale=0.1,
    )
    assert pop == pop_repeat


def test_hybrid_initialization_with_custom_bounds_and_ratios() -> None:
    custom_bounds = build_gene_bounds(
        [
            (9_000.0, 11_000.0),
            (4_000.0, 6_000.0),
            (5.0, 15.0),
            (60.0, 100.0),
            (10.0, 20.0),
            (20.0, 30.0),
            (-600.0, -400.0),
        ]
    )
    pop = initialize_population(
        population_size=8,
        rng=random.Random(7),
        bounds=custom_bounds,
        derived_ratio=1.0,
        perturbation_scale=0.25,
    )
    assert len(pop) == 8
    assert pop[0].to_weights() == DEFAULT_WEIGHTS
    for chrom in pop:
        for bound, val in zip(custom_bounds, chrom.genes):
            assert bound.contains(val)

    # DEFAULT_WEIGHTS'i dışlayan özel sınırları sessizce değiştirmeden reddeder
    narrow_bounds = build_gene_bounds([(0.0, 1.0)] * VECTOR_LENGTH)
    with pytest.raises(ValueError):
        initialize_population(population_size=5, rng=random.Random(7), bounds=narrow_bounds)


@pytest.mark.parametrize("bad_size", [0, -1, True, False, 5.0, None, "10"])
def test_initialize_population_rejects_invalid_size(bad_size: object) -> None:
    with pytest.raises(ValueError):
        initialize_population(population_size=bad_size, rng=random.Random(1))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_ratio", [-0.1, 1.1, True, False, math.nan, math.inf, "0.4"])
def test_initialize_population_rejects_invalid_derived_ratio(bad_ratio: object) -> None:
    with pytest.raises(ValueError):
        initialize_population(
            population_size=5,
            rng=random.Random(1),
            derived_ratio=bad_ratio,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_scale", [-0.01, True, False, math.nan, math.inf, "0.15"])
def test_initialize_population_rejects_invalid_perturbation_scale(bad_scale: object) -> None:
    with pytest.raises(ValueError):
        initialize_population(
            population_size=5,
            rng=random.Random(1),
            perturbation_scale=bad_scale,  # type: ignore[arg-type]
        )


def test_tournament_selection_selects_fittest_and_breaks_ties_reproducibly() -> None:
    pop = initialize_population(population_size=5, rng=random.Random(11))
    fitnesses = [-120.0, -45.0, -80.0, -10.0, -90.0]

    # Tüm popülasyon turnuvası her zaman küresel en iyiyi seçer
    winner = tournament_selection(pop, fitnesses, tournament_size=len(pop), rng=random.Random(1))
    assert winner == pop[3]

    # Boyut-1 turnuvası geçerli bir bireyi tekrarlanabilir şekilde döndürür
    w1 = tournament_selection(pop, fitnesses, tournament_size=1, rng=random.Random(99))
    w2 = tournament_selection(pop, fitnesses, tournament_size=1, rng=random.Random(99))
    assert w1 == w2
    assert w1 in pop

    # Eşit fitness değerleri: deterministik ve tekrarlanabilir eşitlik bozma (ilk örneklenen aday)
    tied_fitnesses = [-50.0] * len(pop)
    rng_a = random.Random(2026)
    rng_b = random.Random(2026)
    expected_first = pop[random.Random(2026).sample(range(len(pop)), 3)[0]]
    assert tournament_selection(pop, tied_fitnesses, tournament_size=3, rng=rng_a) == expected_first
    assert tournament_selection(pop, tied_fitnesses, tournament_size=3, rng=rng_b) == expected_first


def test_tournament_selection_rejects_invalid_inputs() -> None:
    pop = initialize_population(population_size=3, rng=random.Random(5))
    rng = random.Random(5)

    with pytest.raises(ValueError):
        tournament_selection([], [], tournament_size=1, rng=rng)
    with pytest.raises(ValueError):
        tournament_selection(pop, [-1.0, -2.0], tournament_size=2, rng=rng)
    with pytest.raises(ValueError):
        tournament_selection(pop, [-1.0, -2.0, -3.0], tournament_size=0, rng=rng)
    with pytest.raises(ValueError):
        tournament_selection(pop, [-1.0, -2.0, -3.0], tournament_size=4, rng=rng)
    with pytest.raises(ValueError):
        tournament_selection(pop, [-1.0, True, -3.0], tournament_size=2, rng=rng)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        tournament_selection(pop, [-1.0, math.nan, -3.0], tournament_size=2, rng=rng)
    with pytest.raises(ValueError):
        tournament_selection(pop, [-1.0, math.inf, -3.0], tournament_size=2, rng=rng)
    with pytest.raises(TypeError):
        tournament_selection(pop, [-1.0, -2.0, -3.0], tournament_size=2, rng="not_rng")  # type: ignore[arg-type]


def test_arithmetic_crossover_rates_zero_and_one_and_immutability() -> None:
    p1 = Chromosome.from_weights(DEFAULT_WEIGHTS)
    p2 = Chromosome.from_vector([2_000.0, 10_000.0, 50.0, 300.0, 100.0, 150.0, -2_000.0])
    p1_orig = p1.genes
    p2_orig = p2.genes

    # Oran 0.0: sıfır gen değişikliği ve ebeveynlere dokunulmaz
    c1_zero, c2_zero = arithmetic_crossover(p1, p2, crossover_rate=0.0, rng=random.Random(10))
    assert c1_zero.genes == p1_orig
    assert c2_zero.genes == p2_orig
    assert p1.genes == p1_orig
    assert p2.genes == p2_orig

    # Oran 1.0 (tam aritmetik): çocuklar ebeveynler arasında, sınırlar içinde ve tekrarlanabilir olur
    c1_a, c2_a = arithmetic_crossover(p1, p2, crossover_rate=1.0, rng=random.Random(42))
    c1_b, c2_b = arithmetic_crossover(p1, p2, crossover_rate=1.0, rng=random.Random(42))
    assert (c1_a, c2_a) == (c1_b, c2_b)
    for idx, bound in enumerate(DEFAULT_GENE_BOUNDS):
        low = min(p1_orig[idx], p2_orig[idx])
        high = max(p1_orig[idx], p2_orig[idx])
        assert low - 1e-9 <= c1_a[idx] <= high + 1e-9
        assert low - 1e-9 <= c2_a[idx] <= high + 1e-9
        assert bound.contains(c1_a[idx])
        assert bound.contains(c2_a[idx])

    # Gen başına alpha modu
    c1_pg, c2_pg = arithmetic_crossover(
        p1, p2, crossover_rate=1.0, rng=random.Random(42), per_gene_alpha=True
    )
    assert c1_pg != c1_a or c2_pg != c2_a
    for idx, bound in enumerate(DEFAULT_GENE_BOUNDS):
        assert bound.contains(c1_pg[idx])
        assert bound.contains(c2_pg[idx])

    # Ebeveynler hâlâ değişmemiştir
    assert p1.genes == p1_orig
    assert p2.genes == p2_orig


def test_arithmetic_crossover_validates_bounds_and_invalid_inputs() -> None:
    p1 = Chromosome.from_weights(DEFAULT_WEIGHTS)
    p2 = Chromosome.from_vector([2_000.0, 10_000.0, 50.0, 300.0, 100.0, 150.0, -2_000.0])
    narrow_bounds = build_gene_bounds([(0.0, 1.0)] * VECTOR_LENGTH)

    with pytest.raises(ValueError):
        arithmetic_crossover(p1, p2, crossover_rate=0.5, rng=random.Random(1), bounds=narrow_bounds)

    for bad_rate in [-0.1, 1.1, True, False, math.nan, math.inf, "0.5"]:
        with pytest.raises(ValueError):
            arithmetic_crossover(p1, p2, crossover_rate=bad_rate, rng=random.Random(1))  # type: ignore[arg-type]


def test_gaussian_mutation_edge_cases_clamping_and_immutability() -> None:
    base = Chromosome.from_weights(DEFAULT_WEIGHTS)
    orig_genes = base.genes

    # mutation_rate = 0.0 -> sıfır gen değişikliği
    unmutated_rate0 = gaussian_mutation(base, mutation_rate=0.0, rng=random.Random(7), mutation_scale=0.5)
    assert unmutated_rate0.genes == orig_genes
    assert base.genes == orig_genes

    # mutation_rate = 1.0 olsa bile mutation_scale = 0.0 (Sigma = 0) -> sıfır gen değişikliği
    unmutated_sigma0 = gaussian_mutation(base, mutation_rate=1.0, rng=random.Random(7), mutation_scale=0.0)
    assert unmutated_sigma0.genes == orig_genes

    # Pozitif sigma ile mutation_rate = 1.0 -> tüm genleri mutasyona uğratır, tekrarlanabilir ve sınırlanmıştır
    m1 = gaussian_mutation(base, mutation_rate=1.0, rng=random.Random(15), mutation_scale=0.2)
    m2 = gaussian_mutation(base, mutation_rate=1.0, rng=random.Random(15), mutation_scale=0.2)
    assert m1 == m2
    assert m1.genes != orig_genes
    for idx, bound in enumerate(DEFAULT_GENE_BOUNDS):
        assert bound.contains(m1[idx])

    # Gen başına mutation_scale dizisi: 0.0 seçili genlere dokunmazken diğerlerini mutasyona uğratır
    selective_scales = [0.0, 0.25, 0.0, 0.25, 0.0, 0.0, 0.25]
    m_sel = gaussian_mutation(base, mutation_rate=1.0, rng=random.Random(33), mutation_scale=selective_scales)
    assert m_sel[0] == orig_genes[0]
    assert m_sel[2] == orig_genes[2]
    assert m_sel[4] == orig_genes[4]
    assert m_sel[5] == orig_genes[5]
    assert (m_sel[1], m_sel[3], m_sel[6]) != (orig_genes[1], orig_genes[3], orig_genes[6])

    # Özel sınırlar ve çok büyük sigma ile sınır kırpma (clamping) kontrolü
    custom_bounds = build_gene_bounds(
        [
            (9_900.0, 10_100.0),
            (4_900.0, 5_100.0),
            (5.0, 15.0),
            (70.0, 90.0),
            (10.0, 20.0),
            (20.0, 30.0),
            (-550.0, -450.0),
        ]
    )
    m_custom = gaussian_mutation(
        base,
        mutation_rate=1.0,
        rng=random.Random(99),
        mutation_scale=5.0,
        bounds=custom_bounds,
    )
    for idx, bound in enumerate(custom_bounds):
        assert bound.contains(m_custom[idx])

    assert base.genes == orig_genes


def test_gaussian_mutation_rejects_incompatible_bounds_and_invalid_params() -> None:
    base = Chromosome.from_weights(DEFAULT_WEIGHTS)
    rng = random.Random(1)
    narrow_bounds = build_gene_bounds([(0.0, 1.0)] * VECTOR_LENGTH)

    with pytest.raises(ValueError):
        gaussian_mutation(base, mutation_rate=0.5, rng=rng, bounds=narrow_bounds)

    for bad_rate in [-0.1, 1.1, True, False, math.nan, math.inf, "0.2"]:
        with pytest.raises(ValueError):
            gaussian_mutation(base, mutation_rate=bad_rate, rng=rng)  # type: ignore[arg-type]

    for bad_scale in [-0.1, True, False, math.nan, math.inf, "0.1", [0.1] * 6, [0.1, -0.1, 0.1, 0.1, 0.1, 0.1, 0.1]]:
        with pytest.raises(ValueError):
            gaussian_mutation(base, mutation_rate=0.5, rng=rng, mutation_scale=bad_scale)  # type: ignore[arg-type]


def test_generate_dataset_defaults_phases_players_and_tactical_diversity() -> None:
    dataset = generate_dataset(dataset_seed=42)
    assert len(dataset.train) == 18
    assert len(dataset.validation) == 12
    assert len(dataset.test) == 18

    stats = dataset.summarize()
    assert stats.total_positions == 48
    assert stats.train.phase_counts == {"early": 6, "midgame": 6, "late": 6}
    assert stats.validation.phase_counts == {"early": 4, "midgame": 4, "late": 4}
    assert stats.test.phase_counts == {"early": 6, "midgame": 6, "late": 6}

    # Her bölünmede hem PLAYER_1 hem de PLAYER_2 temsil edilmelidir
    for split_stats in (stats.train, stats.validation, stats.test):
        assert split_stats.player_counts[PLAYER_1] > 0
        assert split_stats.player_counts[PLAYER_2] > 0

    # Tüm veri seti genelinde taktiksel çeşitlilik kontrolü
    total_wins = (
        stats.train.tactical_counts["immediate_win"]
        + stats.validation.tactical_counts["immediate_win"]
        + stats.test.tactical_counts["immediate_win"]
    )
    total_blocks = (
        stats.train.tactical_counts["immediate_block"]
        + stats.validation.tactical_counts["immediate_block"]
        + stats.test.tactical_counts["immediate_block"]
    )
    total_gifts = (
        stats.train.tactical_counts["gift_trap"]
        + stats.validation.tactical_counts["gift_trap"]
        + stats.test.tactical_counts["gift_trap"]
    )
    assert total_wins + total_blocks + total_gifts > 0
    assert total_gifts > 0

    # Her pozisyon yasal biçimde tekrar oynatılarak bitiş-dışı (non-terminal) bir duruma ulaşmalıdır
    for pos in dataset.all_positions():
        game = pos.to_game()
        assert not game.is_terminal()
        assert game.get_move_count() == pos.move_count
        low, high = DEFAULT_PHASE_RANGES[pos.phase]
        assert low <= pos.move_count <= high


def test_dataset_reproducibility_and_no_leakage_or_mirror_overlap() -> None:
    ds1 = generate_dataset(train_size=12, val_size=6, test_size=12, dataset_seed=101)
    ds2 = generate_dataset(train_size=12, val_size=6, test_size=12, dataset_seed=101)
    ds3 = generate_dataset(train_size=12, val_size=6, test_size=12, dataset_seed=202)

    assert ds1 == ds2
    assert ds1 != ds3

    # Kanonik anahtar yatay olarak aynalanmış tahtayla eşleşir
    g_left = ConnectFourGame()
    g_right = ConnectFourGame()
    for c_left, c_right in ((0, COLS - 1 - 0), (1, COLS - 1 - 1), (0, COLS - 1 - 0)):
        g_left.make_move(c_left)
        g_right.make_move(c_right)
    assert canonical_board_key(g_left) == canonical_board_key(g_right)

    # Tüm kaynak oyunlar ve kanonik anahtarlar train, validation ve test genelinde benzersizdir
    all_pos = ds1.all_positions()
    assert len({p.source_game_id for p in all_pos}) == len(all_pos)
    assert len({p.canonical_key() for p in all_pos}) == len(all_pos)
    ds1.verify_no_leakage()


def test_dataset_rejects_mirrored_and_same_game_leakage() -> None:
    base_spec = PositionSpec(
        position_id="train_000_early",
        split="train",
        phase="early",
        starting_player=PLAYER_1,
        moves=(0, 1, 2),
        source_game_id=0,
        current_player=PLAYER_2,
        has_immediate_win=False,
        has_immediate_block=False,
        has_gift_trap=False,
    )
    mirrored_spec = PositionSpec(
        position_id="test_000_early",
        split="test",
        phase="early",
        starting_player=PLAYER_1,
        moves=(6, 5, 4),
        source_game_id=1,
        current_player=PLAYER_2,
        has_immediate_win=False,
        has_immediate_block=False,
        has_gift_trap=False,
    )
    same_game_spec = PositionSpec(
        position_id="val_000_early",
        split="validation",
        phase="early",
        starting_player=PLAYER_1,
        moves=(3, 2),
        source_game_id=0,
        current_player=PLAYER_1,
        has_immediate_win=False,
        has_immediate_block=False,
        has_gift_trap=False,
    )

    with pytest.raises(ValueError, match="mirrored"):
        PositionDataset(
            dataset_seed=1,
            train=(base_spec,),
            validation=(),
            test=(mirrored_spec,),
            phase_ranges=dict(DEFAULT_PHASE_RANGES),
            tactical_bias=0.5,
        )

    with pytest.raises(ValueError, match="source_game_id"):
        PositionDataset(
            dataset_seed=1,
            train=(base_spec,),
            validation=(same_game_spec,),
            test=(),
            phase_ranges=dict(DEFAULT_PHASE_RANGES),
            tactical_bias=0.5,
        )


def test_dataset_custom_phase_ranges_up_to_41_and_max_attempts_guard() -> None:
    custom_phases = {
        "early": (2, 6),
        "midgame": (10, 20),
        "late": (29, MAX_NON_TERMINAL_PLY),
    }
    ds = generate_dataset(
        train_size=6,
        val_size=3,
        test_size=6,
        dataset_seed=77,
        phase_ranges=custom_phases,
        tactical_bias=0.7,
        max_attempts=3000,
    )
    assert len(ds.all_positions()) == 15
    for pos in ds.all_positions():
        low, high = custom_phases[pos.phase]
        assert low <= pos.move_count <= high
        assert not pos.to_game().is_terminal()

    with pytest.raises(RuntimeError, match="max_attempts"):
        generate_dataset(train_size=6, val_size=0, test_size=0, dataset_seed=1, max_attempts=2)


def test_dataset_json_roundtrip_and_validation_on_load(tmp_path: Path) -> None:
    dataset = generate_dataset(train_size=6, val_size=3, test_size=6, dataset_seed=19)
    json_path = tmp_path / "positions.json"
    saved = save_dataset(dataset, json_path)
    assert saved == json_path

    loaded = load_dataset(json_path)
    assert loaded == dataset

    # JSON'ı geçersiz/bitiş (terminal) galibiyet dizisi içerecek şekilde boz -> yüklemede hata vermeli
    corrupted = json.loads(json_path.read_text(encoding="utf-8"))
    corrupted["train"][0]["moves"] = [0, 6, 1, 6, 2, 6, 3]  # P1 hemen kazanır -> terminal durum!
    bad_path = tmp_path / "corrupted_terminal.json"
    bad_path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(bad_path)

    # JSON'ı aralık dışı sütun ekleyecek şekilde boz
    corrupted_col = json.loads(json_path.read_text(encoding="utf-8"))
    corrupted_col["train"][0]["moves"] = [0, 9]
    bad_col_path = tmp_path / "corrupted_col.json"
    bad_col_path.write_text(json.dumps(corrupted_col), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(bad_col_path)


def test_generate_dataset_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        generate_dataset(train_size=-1)
    with pytest.raises(ValueError):
        generate_dataset(val_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        generate_dataset(dataset_seed=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        generate_dataset(tactical_bias=1.5)
    with pytest.raises(ValueError):
        generate_dataset(max_attempts=0)
    with pytest.raises(ValueError):
        generate_dataset(phase_ranges={"early": (2, 7), "midgame": (8, 18), "late": (19, 42)})


def test_fitness_evaluator_computes_exact_negative_mean_expanded_nodes() -> None:
    ds = generate_dataset(train_size=3, val_size=0, test_size=0, dataset_seed=15)
    chrom = Chromosome.from_weights(DEFAULT_WEIGHTS)
    orderer = create_weighted_orderer(DEFAULT_WEIGHTS)

    expected_expanded: list[int] = []
    for pos in ds.train:
        res = alphabeta_search(pos.to_game(), depth=3, move_orderer=orderer)
        expected_expanded.append(res.stats.visited_nodes - res.stats.evaluated_nodes)
    expected_mean = sum(expected_expanded) / len(expected_expanded)

    evaluator = FitnessEvaluator(reference_algorithm="minimax", verify_best_move=True)
    ev = evaluator.evaluate(chrom, ds.train, depth=3)

    assert isinstance(ev, FitnessEvaluation)
    assert ev.total_expanded_nodes == sum(expected_expanded)
    assert ev.mean_expanded_nodes == pytest.approx(expected_mean)
    assert ev.fitness == pytest.approx(-expected_mean)
    assert ev.reference_algorithm == "minimax"
    assert ev.verified_best_move is True
    assert ev.num_positions == 3
    assert ev.depth == 3

    convenience_ev = evaluate_chromosome(chrom, ds.train, depth=3, reference_algorithm="minimax")
    assert convenience_ev.fitness == ev.fitness


def test_fitness_cache_uses_exact_tuple_and_isolates_datasets_depths_and_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.ga.fitness as fitness_mod

    ds = generate_dataset(train_size=2, val_size=2, test_size=0, dataset_seed=21)
    ab_calls = 0
    mm_calls = 0
    orig_ab = fitness_mod.alphabeta_search
    orig_mm = fitness_mod.minimax_search

    def tracked_ab(*args: object, **kwargs: object) -> SearchResult:
        nonlocal ab_calls
        ab_calls += 1
        return orig_ab(*args, **kwargs)  # type: ignore[arg-type]

    def tracked_mm(*args: object, **kwargs: object) -> SearchResult:
        nonlocal mm_calls
        mm_calls += 1
        return orig_mm(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(fitness_mod, "alphabeta_search", tracked_ab)
    monkeypatch.setattr(fitness_mod, "minimax_search", tracked_mm)

    evaluator = FitnessEvaluator(reference_algorithm="auto", verify_best_move=False)
    c1 = Chromosome.from_weights(DEFAULT_WEIGHTS)
    c1_exact = Chromosome.from_vector(list(DEFAULT_WEIGHTS.to_vector()))
    tiny_diff = list(DEFAULT_WEIGHTS.to_vector())
    tiny_diff[2] += 1e-6
    c1_perturbed = Chromosome.from_vector(tiny_diff)

    # 1. çağrı: hem fitness hem de referans önbelleklerinde ıskalama (miss)
    evaluator.evaluate(c1, ds.train, depth=2)
    assert ab_calls == 2
    assert mm_calls == 2
    stats = evaluator.get_stats()
    assert isinstance(stats, EvaluatorStats)
    assert stats.fitness_cache_misses == 1
    assert stats.fitness_cache_hits == 0
    assert stats.ref_cache_misses == 2
    assert stats.minimax_ref_calls == 2
    assert stats.alphabeta_ref_calls == 0
    assert stats.verification_search_calls == 0

    # 2. çağrı: birebir eşit kromozomla -> fitness önbellek isabeti (0 yeni arama)
    evaluator.evaluate(c1_exact, ds.train, depth=2)
    assert ab_calls == 2
    assert mm_calls == 2
    assert evaluator.get_stats().fitness_cache_hits == 1

    # 3. çağrı: +1e-6 farkla (yuvarlama yok) -> fitness önbellek ıskalaması, referans önbellek isabeti!
    evaluator.evaluate(c1_perturbed, ds.train, depth=2)
    assert ab_calls == 4
    assert mm_calls == 2
    assert evaluator.get_stats().ref_cache_hits == 2

    # 4. çağrı: validation bölünmesi üzerinde -> train önbelleğinden izole
    evaluator.evaluate(c1, ds.validation, depth=2)
    assert ab_calls == 6
    assert mm_calls == 4

    # 5. çağrı: depth=3 seviyesinde -> depth=2 önbelleğinden izole
    evaluator.evaluate(c1, ds.train, depth=3)
    assert ab_calls == 8
    assert mm_calls == 6

    # 6. çağrı: verify_best_move=True açıldığında -> önbellek üzerinden doğrulama ASLA atlanmamalıdır!
    ev_verified = evaluator.evaluate(c1, ds.train, depth=2, verify_best_move=True)
    assert ev_verified.verified_best_move is True
    assert ab_calls == 10
    assert evaluator.get_stats().verification_search_calls == 2

    # 7. çağrı: reference_algorithm "alphabeta" yapıldığında -> izole referans ve fitness önbellekleri!
    ev_ab_ref = evaluator.evaluate(c1, ds.train, depth=2, reference_algorithm="alphabeta")
    assert ev_ab_ref.reference_algorithm == "alphabeta_raw"
    assert evaluator.get_stats().alphabeta_ref_calls == 2
    assert ab_calls == 14  # 2 referans çağrısı + 2 fitness çağrısı

    # Toplam tutarlılık kontrolü
    final_stats = evaluator.get_stats()
    assert final_stats.total_search_calls == (
        final_stats.fitness_search_calls
        + final_stats.ref_search_calls
        + final_stats.verification_search_calls
    )
    assert final_stats.total_search_time_sec >= 0.0
    assert final_stats.total_evaluation_time_sec >= final_stats.total_search_time_sec


def test_mirrored_positions_are_not_collapsed_in_fitness_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.ga.fitness as fitness_mod

    ab_calls = 0
    orig_ab = fitness_mod.alphabeta_search

    def tracked_ab(*args: object, **kwargs: object) -> SearchResult:
        nonlocal ab_calls
        ab_calls += 1
        return orig_ab(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(fitness_mod, "alphabeta_search", tracked_ab)

    g_left = ConnectFourGame()
    g_right = ConnectFourGame()
    for c_l, c_r in ((0, 6), (1, 5), (0, 6)):
        g_left.make_move(c_l)
        g_right.make_move(c_r)
    assert canonical_board_key(g_left) == canonical_board_key(g_right)

    evaluator = FitnessEvaluator(reference_algorithm="minimax", verify_best_move=False)
    chrom = Chromosome.from_weights(DEFAULT_WEIGHTS)
    evaluator.evaluate(chrom, [g_left], depth=2)
    evaluator.evaluate(chrom, [g_right], depth=2)
    assert ab_calls == 2
    assert evaluator.get_stats().fitness_cache_hits == 0
    assert evaluator.get_stats().ref_cache_hits == 0


def test_verify_best_move_handles_asymmetric_perspective_and_catches_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.ga.fitness as fitness_mod

    # Açık üçlü içeren bitiş-dışı bir pozisyon oluştur -> evaluate_board(g, P1) != -evaluate_board(g, P2)
    asym_game = ConnectFourGame()
    for col in (0, 6, 1, 6, 3, 5):
        asym_game.make_move(col)
    probe = asym_game.clone()
    probe.make_move(4)  # P1'in (5,4) hamlesi yerine (3,6,3,6,3,0) ile dikey açık üçlü kurulur!
    asym_game = ConnectFourGame()
    for col in (3, 6, 3, 6, 3, 0):
        asym_game.make_move(col)
    assert evaluate_board(asym_game, PLAYER_1) != -evaluate_board(asym_game, PLAYER_2)

    chrom = Chromosome.from_weights(DEFAULT_WEIGHTS)
    evaluator = FitnessEvaluator(reference_algorithm="minimax", verify_best_move=True)
    ev = evaluator.evaluate(chrom, [asym_game], depth=3)
    assert ev.verified_best_move is True
    assert evaluator.get_stats().verification_search_calls == 1

    # Orijinal oyun durumu korunmuş olmalıdır
    assert asym_game.get_move_count() == 6
    assert asym_game.get_current_player() == PLAYER_1

    # Hatalı best_score tespiti (Search Equivalence ihlali)
    orig_ab = fitness_mod.alphabeta_search

    def bad_score_ab(g: ConnectFourGame, depth: int, move_orderer: object = None) -> SearchResult:
        res = orig_ab(g, depth=depth, move_orderer=move_orderer)  # type: ignore[arg-type]
        return SearchResult(best_move=res.best_move, best_score=res.best_score + 1, stats=res.stats)

    monkeypatch.setattr(fitness_mod, "alphabeta_search", bad_score_ab)
    with pytest.raises(RuntimeError, match="Equivalence"):
        FitnessEvaluator(reference_algorithm="minimax").evaluate(chrom, [asym_game], depth=2)

    # best_score, ref_score ile eşleşse bile optimal olmayan best_move tespiti
    def bad_move_ab(g: ConnectFourGame, depth: int, move_orderer: object = None) -> SearchResult:
        res = orig_ab(g, depth=depth, move_orderer=move_orderer)  # type: ignore[arg-type]
        bad_col = 0 if res.best_move != 0 else 6
        return SearchResult(best_move=bad_col, best_score=res.best_score, stats=res.stats)

    monkeypatch.setattr(fitness_mod, "alphabeta_search", bad_move_ab)
    with pytest.raises(RuntimeError, match="Optimal move verification failed"):
        FitnessEvaluator(reference_algorithm="minimax", verify_best_move=True).evaluate(chrom, [asym_game], depth=2)


def test_fitness_evaluator_auto_resolution_and_invalid_inputs() -> None:
    assert FitnessEvaluator.resolve_reference_algorithm(4, "auto") == "minimax"
    assert FitnessEvaluator.resolve_reference_algorithm(5, "auto") == "alphabeta_raw"
    assert FitnessEvaluator.resolve_reference_algorithm(6, "minimax") == "minimax"
    assert FitnessEvaluator.resolve_reference_algorithm(2, "alphabeta") == "alphabeta_raw"

    evaluator = FitnessEvaluator()
    chrom = Chromosome.from_weights(DEFAULT_WEIGHTS)
    ds = generate_dataset(train_size=1, val_size=0, test_size=0, dataset_seed=3)

    with pytest.raises(ValueError):
        evaluator.evaluate(chrom, [], depth=2)
    for bad_depth in [0, -1, True, False, 2.5, "2"]:
        with pytest.raises(ValueError):
            evaluator.evaluate(chrom, ds.train, depth=bad_depth)  # type: ignore[arg-type]

    terminal_game = ConnectFourGame()
    for col in (0, 6, 1, 6, 2, 6, 3):
        terminal_game.make_move(col)
    with pytest.raises(ValueError):
        evaluator.evaluate(chrom, [terminal_game], depth=2)

    with pytest.raises(ValueError):
        FitnessEvaluator(reference_algorithm="invalid")
    with pytest.raises(ValueError):
        FitnessEvaluator(verify_best_move="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluator.evaluate_population([], ds.train, depth=2)


def test_ga_config_validation() -> None:
    cfg = GAConfig()
    assert cfg.population_size >= 1
    assert cfg.generations >= 1
    assert cfg.search_depth >= 1

    with pytest.raises(ValueError):
        GAConfig(population_size=0)
    with pytest.raises(ValueError):
        GAConfig(generations=0)
    with pytest.raises(ValueError):
        GAConfig(search_depth=0)
    with pytest.raises(ValueError):
        GAConfig(population_size=4, tournament_size=5)
    with pytest.raises(ValueError):
        GAConfig(population_size=4, elitism_count=5)
    with pytest.raises(ValueError):
        GAConfig(elitism_count=-1)
    with pytest.raises(ValueError):
        GAConfig(seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GAConfig(bounds=build_gene_bounds([(0.0, 1.0)] * VECTOR_LENGTH))


def test_run_ga_history_elitism_determinism_and_population_preservation() -> None:
    ds = generate_dataset(train_size=4, val_size=3, test_size=3, dataset_seed=31)
    # elitism_count=2 ile tek sayı population_size=5, tam popülasyon boyutlandırmasını sınar
    config = GAConfig(
        population_size=5,
        generations=4,
        search_depth=2,
        crossover_rate=0.8,
        mutation_rate=0.3,
        mutation_scale=0.15,
        tournament_size=2,
        elitism_count=2,
        verify_best_move_training=False,
        verify_best_move_final=True,
        seed=77,
    )

    res1 = run_ga(config, train_positions=ds.train, val_positions=ds.validation)
    res2 = run_ga(config, train_positions=ds.train, val_positions=ds.validation)

    assert isinstance(res1, GAResult)
    # history, Nesil 0 + 1..4 nesillerini içerir
    assert len(res1.history) == config.generations + 1
    assert [g.generation for g in res1.history] == [0, 1, 2, 3, 4]
    for g in res1.history:
        assert isinstance(g, GenerationStats)

    # Elitizm, nesiller boyunca monotonik olarak azalmayan best_fitness değerini garanti eder
    for idx in range(1, len(res1.history)):
        assert res1.history[idx].best_fitness >= res1.history[idx - 1].best_fitness
        assert res1.history[idx].best_so_far_fitness >= res1.history[idx - 1].best_so_far_fitness

    # Şu ana kadarki en iyi (best-so-far) temiz biçimde korunur ve elitler önbellek isabeti üretir
    assert res1.best_chromosome == res1.history[-1].best_so_far_chromosome
    assert res1.best_weights == res1.best_chromosome.to_weights()
    assert res1.evaluator_stats.fitness_cache_hits > 0

    # İyileşme 0 veya negatif olsa bile doğrulama karşılaştırması kaydedilir
    assert isinstance(res1.validation_comparison, ValidationComparison)
    assert res1.validation_comparison.evolved_evaluation.verified_best_move is True

    # Birebir duvar saati (wall-clock) süreleri gerektirmeden determinizm kontrolü
    assert res1.best_weights == res2.best_weights
    assert res1.best_chromosome == res2.best_chromosome
    assert [
        (g.generation, g.best_fitness, g.mean_fitness, g.best_so_far_fitness, g.best_chromosome)
        for g in res1.history
    ] == [
        (g.generation, g.best_fitness, g.mean_fitness, g.best_so_far_fitness, g.best_chromosome)
        for g in res2.history
    ]


def test_run_ga_tracks_best_so_far_when_elitism_zero_and_warns_on_full_elitism() -> None:
    ds = generate_dataset(train_size=3, val_size=0, test_size=0, dataset_seed=55)

    # elitism_count = 0: tüm nesiller boyunca küresel best-so-far bireyini takip eder
    cfg_no_elite = GAConfig(
        population_size=4,
        generations=4,
        search_depth=2,
        crossover_rate=0.9,
        mutation_rate=1.0,
        mutation_scale=0.35,
        tournament_size=2,
        elitism_count=0,
        seed=12,
    )
    res_no_elite = run_ga(cfg_no_elite, train_positions=ds.train)
    assert len(res_no_elite.history) == 5
    max_gen_fitness = max(g.best_fitness for g in res_no_elite.history)
    assert res_no_elite.best_train_evaluation.fitness == max_gen_fitness
    assert res_no_elite.history[-1].best_so_far_fitness == max_gen_fitness

    # elitism_count == population_size uyarı (UserWarning) üretir
    cfg_full_elite = GAConfig(
        population_size=4,
        generations=2,
        search_depth=2,
        tournament_size=2,
        elitism_count=4,
        seed=12,
    )
    with pytest.warns(UserWarning, match="elitism_count equals population_size"):
        res_full = run_ga(cfg_full_elite, train_positions=ds.train)
    assert res_full.history[-1].best_chromosome == res_full.history[0].best_chromosome


def test_run_ga_and_multi_seed_reject_test_split_and_distinguish_recursive_calls() -> None:
    ds = generate_dataset(train_size=3, val_size=3, test_size=3, dataset_seed=91)
    cfg = GAConfig(
        population_size=4,
        generations=2,
        search_depth=2,
        tournament_size=2,
        elitism_count=1,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )

    with pytest.raises(ValueError, match="test"):
        run_ga(cfg, train_positions=ds.test)
    with pytest.raises(ValueError, match="test"):
        run_ga(cfg, train_positions=ds.train, val_positions=ds.test)
    with pytest.raises(ValueError, match="test"):
        run_multi_seed_ga(cfg, seeds=[1, 2], train_positions=ds.train, val_positions=ds.test)

    # Çoklu-seed seçimi yalnızca validation üzerinden yapılır
    ms_res = run_multi_seed_ga(cfg, seeds=[10, 20], train_positions=ds.train, val_positions=ds.validation)
    assert isinstance(ms_res, MultiSeedGAResult)
    assert ms_res.seeds == (10, 20)
    assert len(ms_res.runs) == 2
    assert ms_res.selected_weights == ms_res.best_run.best_weights
    assert ms_res.validation_comparison == ms_res.best_run.validation_comparison

    # Doğrulama istatistikleri kontroller ile özyinelemeli doğrulama çağrılarını ayırt eder
    eval_stats = ms_res.best_run.evaluator_stats
    assert eval_stats.verification_search_calls > 0
    assert eval_stats.actual_recursive_search_calls == (
        eval_stats.fitness_search_calls
        + eval_stats.ref_search_calls
        + eval_stats.verification_recursive_calls
    )


def test_ga_weights_and_results_json_persistence(tmp_path: Path) -> None:
    ds = generate_dataset(train_size=3, val_size=2, test_size=2, dataset_seed=44)
    cfg = GAConfig(population_size=4, generations=2, search_depth=2, tournament_size=2, elitism_count=1)
    ms_res = run_multi_seed_ga(cfg, seeds=[7, 8], train_positions=ds.train, val_positions=ds.validation)

    weights_path = tmp_path / "best_weights.json"
    save_weights(ms_res.selected_weights, weights_path)
    loaded_weights = load_weights(weights_path)
    assert loaded_weights == ms_res.selected_weights

    ga_result_path = tmp_path / "ga_run.json"
    save_ga_result(ms_res.best_run, ga_result_path)
    ga_payload = json.loads(ga_result_path.read_text(encoding="utf-8"))
    assert ga_payload["seed"] == ms_res.best_run.seed
    assert len(ga_payload["history"]) == cfg.generations + 1
    assert ga_payload["config"]["population_size"] == cfg.population_size

    ms_path = tmp_path / "multi_seed.json"
    save_multi_seed_result(ms_res, ms_path)
    ms_payload = json.loads(ms_path.read_text(encoding="utf-8"))
    assert ms_payload["seeds"] == [7, 8]
    assert len(ms_payload["runs"]) == 2
    assert "improved_over_default" in ms_payload["validation_summary"]


def test_ga_end_to_end_pipeline_and_saved_weights_in_search(tmp_path: Path) -> None:
    # Özel küçük entegrasyon veri seti (nihai deney veri setlerinden ayrı)
    ds = generate_dataset(train_size=3, val_size=3, test_size=3, dataset_seed=707)
    cfg = GAConfig(
        population_size=4,
        generations=2,
        search_depth=3,
        tournament_size=2,
        elitism_count=1,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )

    ms_res = run_multi_seed_ga(cfg, seeds=[101, 202], train_positions=ds.train, val_positions=ds.validation)
    weights_path = tmp_path / "integration_weights.json"
    save_weights(ms_res.selected_weights, weights_path)
    loaded_weights = load_weights(weights_path)
    assert isinstance(loaded_weights, MoveOrderingWeights)
    assert loaded_weights == ms_res.selected_weights

    # Yüklenen ağırlıkları bağımsız test bölünmesi üzerinde katı doğrulamayla değerlendir
    test_chrom = Chromosome.from_weights(loaded_weights)
    test_eval = FitnessEvaluator(reference_algorithm="minimax", verify_best_move=True).evaluate(
        test_chrom, ds.test, depth=3
    )
    assert test_eval.verified_best_move is True

    # Tüm fazlar boyunca Oyun Motoru ve Minimax/Alpha-Beta ile doğrudan entegrasyon kontrolü
    orderer = create_weighted_orderer(loaded_weights)
    for pos in ds.test:
        game_mm = pos.to_game()
        game_ab = pos.to_game()
        before_board = game_ab.get_board_copy()
        before_player = game_ab.get_current_player()
        before_count = game_ab.get_move_count()

        mm_res = minimax_search(game_mm, depth=3)
        ab_res = alphabeta_search(game_ab, depth=3, move_orderer=orderer)

        assert ab_res.best_score == mm_res.best_score
        assert ab_res.stats.visited_nodes <= mm_res.stats.visited_nodes
        assert ab_res.stats.evaluated_nodes <= mm_res.stats.evaluated_nodes
        assert game_ab.get_board_copy() == before_board
        assert game_ab.get_current_player() == before_player
        assert game_ab.get_move_count() == before_count


def test_best_so_far_survives_generation_regression_without_elitism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = generate_dataset(train_size=2, val_size=0, test_size=0, dataset_seed=708)
    orig_eval = FitnessEvaluator.evaluate

    # Deterministik sentetik yörünge: Nesil 1 -10.0 ile zirve yapar, Nesil 2 -80.0'a geriler
    call_counter = 0

    def regressive_eval(
        self: FitnessEvaluator,
        chromosome: Chromosome,
        positions: object,
        depth: int,
        **kwargs: object,
    ) -> FitnessEvaluation:
        nonlocal call_counter
        idx = call_counter
        call_counter += 1
        if idx < 3:
            mean_exp = 50.0  # Nesil 0
        elif idx == 4:
            mean_exp = 10.0  # Nesil 1 kazananı
        elif idx < 6:
            mean_exp = 60.0  # Nesil 1 diğerleri
        else:
            mean_exp = 80.0  # Nesil 2 gerilemesi
        return FitnessEvaluation(
            chromosome=chromosome,
            fitness=-mean_exp,
            mean_expanded_nodes=mean_exp,
            total_expanded_nodes=int(mean_exp * 2),
            mean_visited_nodes=mean_exp * 2,
            mean_evaluated_nodes=mean_exp,
            mean_cutoffs=1.0,
            search_time_sec=0.0,
            depth=depth,
            num_positions=2,
            reference_algorithm="minimax",
            verified_best_move=False,
        )

    monkeypatch.setattr(FitnessEvaluator, "evaluate", regressive_eval)
    cfg_no_elite = GAConfig(
        population_size=3,
        generations=2,
        search_depth=2,
        tournament_size=2,
        elitism_count=0,
        mutation_rate=1.0,
        seed=5,
    )
    res_no_elite = run_ga(cfg_no_elite, train_positions=ds.train)
    assert res_no_elite.history[1].best_fitness == -10.0
    assert res_no_elite.history[2].best_fitness == -80.0
    assert res_no_elite.history[2].best_fitness < res_no_elite.history[1].best_fitness
    assert res_no_elite.best_train_evaluation.fitness == -10.0
    assert res_no_elite.best_chromosome == res_no_elite.history[1].best_chromosome

    # Gerçek evaluate metodunu geri yükle ve elitism=1'in gerçek değerlendirmelerde gerilemeyi önlediğini doğrula
    monkeypatch.setattr(FitnessEvaluator, "evaluate", orig_eval)
    cfg_elite = GAConfig(
        population_size=3,
        generations=2,
        search_depth=2,
        tournament_size=2,
        elitism_count=1,
        seed=5,
    )
    res_elite = run_ga(cfg_elite, train_positions=ds.train)
    assert res_elite.history[2].best_fitness >= res_elite.history[1].best_fitness


def test_multi_seed_selects_by_validation_even_when_train_is_opposite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = generate_dataset(train_size=2, val_size=2, test_size=2, dataset_seed=709)
    evaluator_run_id: dict[FitnessEvaluator, int] = {}

    def opposing_eval(
        self: FitnessEvaluator,
        chromosome: Chromosome,
        positions: object,
        depth: int,
        **kwargs: object,
    ) -> FitnessEvaluation:
        split = positions[0].split  # type: ignore[index]
        assert split != "test"
        run_idx = evaluator_run_id.setdefault(self, len(evaluator_run_id))

        # Çalıştırma 0 (seed=11) train'de kazanır (-5 vs -30), Çalıştırma 1 (seed=22) validation'da kazanır (-10 vs -90)
        if chromosome.to_weights() == DEFAULT_WEIGHTS:
            mean_exp = 100.0
        elif split == "train":
            mean_exp = 5.0 if run_idx == 0 else 30.0
        else:
            mean_exp = 90.0 if run_idx == 0 else 10.0

        return FitnessEvaluation(
            chromosome=chromosome,
            fitness=-mean_exp,
            mean_expanded_nodes=mean_exp,
            total_expanded_nodes=int(mean_exp * 2),
            mean_visited_nodes=mean_exp * 2,
            mean_evaluated_nodes=mean_exp,
            mean_cutoffs=1.0,
            search_time_sec=0.0,
            depth=depth,
            num_positions=2,
            reference_algorithm="minimax",
            verified_best_move=bool(kwargs.get("verify_best_move", False)),
        )

    monkeypatch.setattr(FitnessEvaluator, "evaluate", opposing_eval)
    cfg = GAConfig(
        population_size=4,
        generations=2,
        search_depth=2,
        tournament_size=2,
        elitism_count=1,
    )
    ms_res = run_multi_seed_ga(cfg, seeds=[11, 22], train_positions=ds.train, val_positions=ds.validation)

    best_by_train = max(ms_res.runs, key=lambda r: r.best_train_evaluation.fitness)
    best_by_val = max(
        ms_res.runs,
        key=lambda r: r.validation_comparison.evolved_evaluation.fitness,  # type: ignore[union-attr]
    )
    assert best_by_train.seed == 11
    assert best_by_val.seed == 22
    assert ms_res.best_run.seed == best_by_val.seed
    assert ms_res.selected_weights == best_by_val.best_weights


def test_ga_module_ast_isolation() -> None:
    # AST denetimi: src/ga modüllerinin yasaklı paketleri içe aktarmadığını ve _board özniteliğine erişmediğini doğrular
    forbidden = {"experiments", "ui", "pytest"}
    ga_dir = Path("src/ga")
    py_files = list(ga_dir.glob("*.py"))
    assert len(py_files) >= 5

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "_board"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                assert parts.isdisjoint(forbidden)
                assert node.module != "src.game.board"

    assert {"GAConfig", "GAResult", "MultiSeedGAResult", "run_ga", "run_multi_seed_ga"}.issubset(
        set(ga_pkg.__all__)
    )


def test_ga_remaining_edge_cases_and_json_corruption(tmp_path: Path) -> None:
    ds = generate_dataset(train_size=2, val_size=2, test_size=2, dataset_seed=710)

    # Minimum sınır çalıştırması: population_size=1, generations=1, tournament_size=1
    min_cfg = GAConfig(
        population_size=1,
        generations=1,
        search_depth=2,
        tournament_size=1,
        elitism_count=0,
    )
    min_res = run_ga(min_cfg, train_positions=ds.train)
    assert len(min_res.history) == 2
    assert min_res.best_weights == DEFAULT_WEIGHTS

    # run_multi_seed_ga için geçersiz seed değerleri
    with pytest.raises(ValueError):
        run_multi_seed_ga(min_cfg, seeds=[], train_positions=ds.train, val_positions=ds.validation)
    with pytest.raises(ValueError):
        run_multi_seed_ga(min_cfg, seeds=[True, 42], train_positions=ds.train, val_positions=ds.validation)

    # load_weights JSON bozulma kontrolleri
    bad_w1 = tmp_path / "missing_vec.json"
    bad_w1.write_text(json.dumps({"other": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_weights(bad_w1)

    bad_w2 = tmp_path / "bad_bool_vec.json"
    bad_w2.write_text(json.dumps({"weights_vector": [True, 1, 2, 3, 4, 5, 6]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_weights(bad_w2)

    # load_dataset metadata ve yinelenen ID bozulma kontrolleri
    ds_path = tmp_path / "ds.json"
    save_dataset(ds, ds_path)

    bad_player_ds = json.loads(ds_path.read_text(encoding="utf-8"))
    bad_player_ds["train"][0]["current_player"] = 3 - bad_player_ds["train"][0]["current_player"]
    p_bad_player = tmp_path / "bad_player.json"
    p_bad_player.write_text(json.dumps(bad_player_ds), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(p_bad_player)

    bad_tactic_ds = json.loads(ds_path.read_text(encoding="utf-8"))
    bad_tactic_ds["train"][0]["has_immediate_win"] = not bad_tactic_ds["train"][0]["has_immediate_win"]
    p_bad_tactic = tmp_path / "bad_tactic.json"
    p_bad_tactic.write_text(json.dumps(bad_tactic_ds), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(p_bad_tactic)

    bad_dup_ds = json.loads(ds_path.read_text(encoding="utf-8"))
    bad_dup_ds["validation"][0]["position_id"] = bad_dup_ds["train"][0]["position_id"]
    p_bad_dup = tmp_path / "bad_dup.json"
    p_bad_dup.write_text(json.dumps(bad_dup_ds), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(p_bad_dup)

    # FitnessEvaluator.clear_cache() kümülatif istatistikleri korurken yeniden değerlendirmeye zorlar
    evaluator = FitnessEvaluator(reference_algorithm="minimax")
    chrom = Chromosome.from_weights(DEFAULT_WEIGHTS)
    evaluator.evaluate(chrom, ds.train, depth=2)
    evaluator.evaluate(chrom, ds.train, depth=2)
    assert evaluator.get_stats().fitness_cache_hits == 1
    evaluator.clear_cache()
    evaluator.evaluate(chrom, ds.train, depth=2)
    assert evaluator.get_stats().fitness_cache_misses == 2
    assert evaluator.get_stats().fitness_cache_hits == 1


def test_pilot_tactical_diversity_and_test_split_isolation(tmp_path: Path) -> None:
    ds = find_tactically_diverse_dataset(
        train_size=12,
        val_size=12,
        test_size=12,
        start_seed=42,
        max_seed_scans=50,
        tactical_bias=0.5,
    )
    assert has_full_tactical_and_phase_coverage(ds) is True
    ds.verify_no_leakage()

    # Pilot yardımcıları test bölünmesi pozisyonlarını reddetmelidir
    with pytest.raises(ValueError, match="test"):
        measure_single_eval_cost(ds.test, depths=(2,))
    with pytest.raises(ValueError, match="test"):
        run_timing_pilot_at_depth(ds.train, ds.test, depth=2, population_size=3, generations=1)

    # Tekil değerlendirme maliyeti medyan zamanlamayı kullanır ve metrikleri raporlar
    costs = measure_single_eval_cost(ds.train[:3], depths=(2, 3), timing_repeats=3)
    assert len(costs) == 2
    assert costs[0]["depth"] == 2
    assert costs[1]["depth"] == 3
    assert costs[0]["timing_repeats"] == 3
    assert costs[0]["median_total_time_sec"] >= 0.0

    # Uçtan uca Adım 8.A çalıştırıcısı harici yapay olguları temiz biçimde yazar
    out_dir = tmp_path / "ga_pilot_results"
    report = run_step_8a_pilot(
        output_dir=out_dir,
        size_configs=((6, 6, 6),),
        candidate_size=(6, 6, 6),
        start_seed=42,
        tactical_bias=0.5,
        timing_repeats=2,
    )
    assert (out_dir / "ga_dataset_candidate.json").exists()
    assert (out_dir / "step_8a_timing_and_dataset_study.json").exists()
    assert report["step"] == "8.A"
    loaded = load_dataset(out_dir / "ga_dataset_candidate.json")
    assert has_full_tactical_and_phase_coverage(loaded) is True


def test_pilot_tuning_helpers_cross_depth_and_test_isolation() -> None:
    ds = generate_dataset(train_size=3, val_size=3, test_size=3, dataset_seed=711)
    cfg = GAConfig(
        population_size=3,
        generations=1,
        search_depth=2,
        tournament_size=2,
        elitism_count=1,
        verify_best_move_training=False,
        verify_best_move_final=True,
    )

    with pytest.raises(ValueError, match="test"):
        run_tuning_experiment("bad", cfg, [1, 2], ds.train, ds.test)

    summary, ms_res = run_tuning_experiment("T_test", cfg, [11, 22, 33], ds.train, ds.validation, note="unit")
    assert summary["label"] == "T_test"
    assert len(summary["per_seed"]) == 3
    assert summary["best_val_expanded_nodes"] <= summary["worst_val_expanded_nodes"]

    cross = evaluate_cross_depth_seeds("T7_test", ms_res, ds.validation, target_depth=3)
    assert cross["target_eval_depth"] == 3
    assert len(cross["per_seed"]) == 3
    assert "mean_elapsed_sec" in cross
    assert select_best_tuning_entry([summary, cross])["label"] in {"T_test", "T7_test"}
    with pytest.raises(ValueError, match="test"):
        evaluate_cross_depth_seeds("bad_cross", ms_res, ds.test, target_depth=3)


def test_step_8c_final_eval_demo_replay_and_plots(tmp_path: Path) -> None:
    ds = generate_dataset(train_size=3, val_size=3, test_size=3, dataset_seed=712)
    ds_path = tmp_path / "ds.json"
    save_dataset(ds, ds_path)

    cfg = GAConfig(population_size=3, generations=1, search_depth=2, tournament_size=2, elitism_count=1)
    t4_summary, _ = run_tuning_experiment("T4", cfg, [11, 22], ds.train, ds.validation)
    t6_summary = dict(t4_summary)
    t6_summary["label"] = "T6"
    t7_summary = dict(t4_summary)
    t7_summary["label"] = "T7"

    tuning_path = tmp_path / "tuning.json"
    tuning_path.write_text(
        json.dumps({"experiments": [t4_summary, t6_summary, t7_summary]}),
        encoding="utf-8",
    )

    # demo_play biçimine uyan sentetik mini demo günlüğü
    demo_game = ConnectFourGame()
    demo_game.make_move(3)
    res_def = alphabeta_search(demo_game.clone(), depth=2, move_orderer=create_weighted_orderer(DEFAULT_WEIGHTS))
    demo_log_path = tmp_path / "demo_log.json"
    demo_log_path.write_text(
        json.dumps(
            {
                "sessions": [
                    {
                        "session_id": "s1",
                        "search_depth": 2,
                        "status": "WIN_PLAYER_2",
                        "ai_turns": [
                            {
                                "turn_index": 1,
                                "starting_player": 1,
                                "moves_before_ai": [3],
                                "depth": 2,
                                "minimax_score": res_def.best_score,
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_8c"
    report = run_step_8c_final_evaluation(
        dataset_path=ds_path,
        tuning_results_path=tuning_path,
        output_dir=out_dir,
        demo_log_path=demo_log_path,
        source_label="T4",
        timing_repeats=3,
    )
    assert report["retrained"] is False
    assert (out_dir / "ga_best_weights.json").exists()
    assert (out_dir / "ga_final_config.json").exists()
    assert (out_dir / "step_8c_final_evaluation.json").exists()
    assert (out_dir / "ga_tuning_progression.png").exists()
    assert (out_dir / "ga_test_and_demo_comparison.png").exists()
    assert len(report["test_evaluation"]) == 2
    assert report["test_evaluation"][0]["minimax_agreement_rate"] == 1.0
    assert report["demo_replay_evaluation"]["num_sessions_evaluated"] == 1
    assert load_weights(out_dir / "ga_best_weights.json") == MoveOrderingWeights.from_vector(
        t4_summary["selected_weights"]
    )


def test_stage_8d_multi_depth_visited_tiebreak_mixed_dataset_and_fair_timing(tmp_path: Path) -> None:
    # 1. Dışlanan anahtarlı karma-politika veri seti, veri setleri arası sızıntıyı önler
    prior_ds = generate_dataset(train_size=3, val_size=3, test_size=3, dataset_seed=720)
    prior_path = tmp_path / "prior.json"
    save_dataset(prior_ds, prior_path)
    prior_keys = extract_canonical_keys_from_dataset(prior_ds)

    new_ds = build_stage_8d_dataset(
        tmp_path / "ds_8d.json",
        train_size=6,
        val_size=6,
        test_size=6,
        start_seed=900,
        exclude_dataset_path=prior_path,
    )
    new_ds.verify_no_leakage()
    assert extract_canonical_keys_from_dataset(new_ds).isdisjoint(prior_keys)

    # 2. Ziyaret edilen düğüm (Visited Nodes) ikincil eşitlik bozucusu tournament_selection içindeki tam eşitlikleri çözer
    pop = initialize_population(population_size=3, rng=random.Random(10))
    tied_primary = [-20.0, -20.0, -20.0]
    secondary_visited = [-80.0, -50.0, -90.0]
    winner = tournament_selection(
        pop, tied_primary, tournament_size=3, rng=random.Random(1), secondary_fitnesses=secondary_visited
    )
    assert winner == pop[1]

    # 3. Normalize Çok-Derinlikli Fitness: DEFAULT_WEIGHTS tam olarak -1.0 puan alır
    evaluator = FitnessEvaluator(reference_algorithm="minimax", verify_best_move=True)
    def_chrom = Chromosome.from_weights(DEFAULT_WEIGHTS)
    md_ev = evaluator.evaluate_multi_depth(def_chrom, new_ds.train[:3], depths=(2, 3))
    assert md_ev.normalized_multi_depth is True
    assert md_ev.depths == (2, 3)
    assert md_ev.fitness == pytest.approx(-1.0)
    assert md_ev.secondary_fitness == pytest.approx(-1.0)

    # 4. Çok-derinlikli GA + ziyaret edilen düğüm eşitlik bozucu + tam geçmiş kaydı + dönüşümlü zamanlama
    cfg = GAConfig(
        population_size=4,
        generations=2,
        search_depth=3,
        tournament_size=2,
        elitism_count=1,
        use_visited_tiebreak=True,
        multi_depth_depths=(2, 3),
        multi_depth_weights=(0.5, 0.5),
    )
    summary, _ = run_tuning_experiment("D_unit", cfg, [11, 22], new_ds.train[:3], new_ds.validation[:3])
    assert len(summary["per_seed"][0]["history"]) == cfg.generations + 1

    comp = evaluate_weights_comparison_on_positions(
        new_ds.validation[:2],
        depths=(2,),
        evolved_weights=MoveOrderingWeights.from_vector(summary["selected_weights"]),
        timing_repeats=3,
    )[0]
    assert comp["default_weights_metrics"]["timing_mode"] == "interleaved_warmup"
    assert "iqr_total_time_sec" in comp["default_weights_metrics"]

    e1 = {"label": "A", "val_expanded_mean": 18.0, "val_expanded_std": 1.2, "mean_elapsed_sec": 5.0}
    e2 = {"label": "B", "val_expanded_mean": 18.0, "val_expanded_std": 0.5, "mean_elapsed_sec": 7.0}
    e3 = {"label": "C", "val_expanded_mean": 17.5, "val_expanded_std": 2.0, "mean_elapsed_sec": 9.0}
    assert select_best_tuning_entry([e1, e2, e3])["label"] == "C"
    assert select_best_tuning_entry([e1, e2])["label"] == "B"


def test_stage_8d_three_way_evaluation_and_plots(tmp_path: Path) -> None:
    """Aşama 8.D Adım 3 üç yönlü adil karşılaştırma ve grafik yardımcılarını doğrular."""
    from src.ga import evaluate_three_way_comparison_on_positions, generate_stage_8d_plots

    ds = generate_dataset(
        train_size=2,
        val_size=2,
        test_size=2,
        dataset_seed=321,
        tactical_bias=0.0,
        generation_policy="mixed",
    )
    t4_w = MoveOrderingWeights(12000.0, 4500.0, 15.0, 90.0, 20.0, 30.0, -600.0)
    d2_w = MoveOrderingWeights(15000.0, 4800.0, 25.0, 120.0, 18.0, 60.0, -1000.0)

    eval_list = evaluate_three_way_comparison_on_positions(
        ds.test,
        depths=(2,),
        default_weights=DEFAULT_WEIGHTS,
        prior_t4_weights=t4_w,
        d2_weights=d2_w,
        timing_repeats=3,
        verify_best_move=True,
    )
    assert len(eval_list) == 1
    entry = eval_list[0]
    assert entry["minimax_agreement_rate"] == 1.0
    assert entry["verified_best_move"] is True
    for model_key in ("default", "prior_t4", "d2_seed_101"):
        assert entry["metrics"][model_key]["timing_mode"] == "interleaved_group_warmup"
        assert entry["verification"][model_key]["verified_best_move"] is True
    assert set(entry["comparisons"].keys()) == {"prior_t4_vs_default", "d2_vs_default", "d2_vs_prior_t4"}

    fake_opt = {
        "experiments": [
            {
                "label": "D2",
                "per_seed": [
                    {
                        "seed": 101,
                        "history": [
                            {"generation": 0, "best_fitness": -10.0},
                            {"generation": 1, "best_fitness": -9.5},
                        ],
                    }
                ],
            },
            {
                "label": "D3",
                "per_seed": [
                    {
                        "seed": 101,
                        "history": [
                            {"generation": 0, "best_fitness": -1.0},
                            {"generation": 1, "best_fitness": -0.98},
                        ],
                    }
                ],
            },
        ]
    }
    fake_final = {"test_evaluation": eval_list, "demo_replay_evaluation": {"overall_by_depth": []}}
    plots = generate_stage_8d_plots(fake_opt, fake_final, tmp_path)
    assert len(plots) == 2
    for p in plots:
        assert Path(p).exists() and Path(p).stat().st_size > 0
