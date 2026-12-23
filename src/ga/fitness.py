"""Uygunluk (fitness) değerlendirmesi, referans skor önbelleklemesi ve tam demet uygunluk önbelleklemesi."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from src.game import ConnectFourGame
from src.search import (
    DEFAULT_WEIGHTS,
    WIN_SCORE,
    MoveOrderer,
    alphabeta_search,
    create_weighted_orderer,
    evaluate_board,
    evaluate_terminal,
    minimax_search,
)

from .chromosome import Chromosome, _validate_finite_number, _validate_positive_int
from .positions import PositionSpec

REFERENCE_ALGORITHMS: Final[tuple[str, ...]] = ("auto", "minimax", "alphabeta")

ExactBoardKey = tuple[int, tuple[tuple[int, ...], ...]]
DatasetFingerprint = tuple[tuple[object, ...], ...]
FitnessCacheKey = tuple[tuple[float, ...], DatasetFingerprint, int, str, bool]
RefCacheKey = tuple[ExactBoardKey, int, str]


def _exact_board_key(game: ConnectFourGame) -> ExactBoardKey:
    """Tam yönelimi koruyan, aynalanmamış tahta durumu anahtarı döndürür."""
    grid = game.get_board_copy()
    return (game.get_current_player(), tuple(tuple(row) for row in grid))


def _validate_reference_algorithm(reference_algorithm: object) -> str:
    if not isinstance(reference_algorithm, str) or reference_algorithm not in REFERENCE_ALGORITHMS:
        raise ValueError(
            f"reference_algorithm must be one of {REFERENCE_ALGORITHMS}, got {reference_algorithm!r}."
        )
    return reference_algorithm


def _prepare_positions(
    positions: Sequence[PositionSpec | ConnectFourGame],
) -> tuple[list[tuple[ExactBoardKey, ConnectFourGame]], DatasetFingerprint]:
    """Boş olmayan pozisyonları doğrular; klonlanmış oyunları ve deterministik veri seti parmak izini oluşturur."""
    if isinstance(positions, (str, bytes)) or not isinstance(positions, Sequence) or len(positions) == 0:
        raise ValueError("positions must be a non-empty sequence of PositionSpec or ConnectFourGame.")

    prepared: list[tuple[ExactBoardKey, ConnectFourGame]] = []
    fp_items: list[tuple[object, ...]] = []

    for idx, item in enumerate(positions):
        if isinstance(item, PositionSpec):
            game = item.to_game()
            board_key = _exact_board_key(game)
            prepared.append((board_key, game))
            fp_items.append(("spec", item.position_id, item.starting_player, item.moves))
        elif isinstance(item, ConnectFourGame):
            if item.is_terminal():
                raise ValueError(f"positions[{idx}] is already terminal; only non-terminal positions are allowed.")
            game = item.clone()
            board_key = _exact_board_key(game)
            prepared.append((board_key, game))
            fp_items.append(("game", board_key[0], item.get_move_count(), board_key[1]))
        else:
            raise TypeError(
                f"positions[{idx}] must be PositionSpec or ConnectFourGame, got {type(item).__name__}."
            )

    return prepared, tuple(fp_items)


def _alphabeta_fixed_root(
    game: ConnectFourGame,
    remaining_depth: int,
    alpha: int,
    beta: int,
    is_maximizing: bool,
    root_player: int,
    orderer: MoveOrderer,
) -> int:
    """Perspektif kontrollerinde root_player'ı sabit tutan Fail-Soft Alpha-Beta yardımcısı."""
    if game.is_terminal():
        return evaluate_terminal(game, root_player, remaining_depth)
    if remaining_depth == 0:
        return evaluate_board(game, root_player)

    legal_moves = orderer(game, game.get_legal_moves())

    if is_maximizing:
        best_val: int | None = None
        for col in legal_moves:
            game.make_move(col)
            try:
                val = _alphabeta_fixed_root(
                    game, remaining_depth - 1, alpha, beta, False, root_player, orderer
                )
            finally:
                game.undo_move()
            if best_val is None or val > best_val:
                best_val = val
            if best_val > alpha:
                alpha = best_val
            if alpha >= beta:
                break
        assert best_val is not None
        return best_val

    best_val = None
    for col in legal_moves:
        game.make_move(col)
        try:
            val = _alphabeta_fixed_root(
                game, remaining_depth - 1, alpha, beta, True, root_player, orderer
            )
        finally:
            game.undo_move()
        if best_val is None or val < best_val:
            best_val = val
        if best_val < beta:
            beta = best_val
        if alpha >= beta:
            break
    assert best_val is not None
    return best_val


def _verify_chosen_move_score(
    game: ConnectFourGame,
    chosen_move: int,
    depth: int,
    root_player: int,
    orderer: MoveOrderer,
) -> tuple[int, int, int, float]:
    """Sıra değiştikten sonra seçilen hamleyi root_player'ın sabit perspektifinden değerlendirir.

    (score, verification_checks, recursive_search_calls, elapsed_sec) demetini döndürür.
    """
    start = time.perf_counter()
    child = game.clone()
    child.make_move(chosen_move)

    recursive_calls = 0
    if child.is_terminal():
        score = evaluate_terminal(child, root_player, depth - 1)
    elif depth == 1:
        score = evaluate_board(child, root_player)
    else:
        # Kök hamlesi yapıldığı için alt düğümde sıra rakiptedir (minimizing) ve derinlik 1 eksilir
        bound = WIN_SCORE + depth + 1
        recursive_calls = 1
        score = _alphabeta_fixed_root(
            game=child,
            remaining_depth=depth - 1,
            alpha=-bound,
            beta=bound,
            is_maximizing=False,
            root_player=root_player,
            orderer=orderer,
        )
    elapsed = time.perf_counter() - start
    return score, 1, recursive_calls, elapsed


@dataclass(frozen=True)
class FitnessEvaluation:
    """Tek bir kromozom için birleştirilmiş Alpha-Beta arama performansı ve uygunluk (fitness) sonucu."""

    chromosome: Chromosome
    fitness: float
    mean_expanded_nodes: float
    total_expanded_nodes: int
    mean_visited_nodes: float
    mean_evaluated_nodes: float
    mean_cutoffs: float
    search_time_sec: float
    depth: int
    num_positions: int
    reference_algorithm: str
    verified_best_move: bool
    secondary_fitness: float = 0.0
    normalized_multi_depth: bool = False
    depths: tuple[int, ...] = ()
    per_depth_mean_expanded: dict[int, float] | None = None


@dataclass(frozen=True)
class EvaluatorStats:
    """FitnessEvaluator tarafından izlenen ayrıntılı önbellek ve arama çağrısı sayaçları."""

    fitness_cache_hits: int
    fitness_cache_misses: int
    ref_cache_hits: int
    ref_cache_misses: int
    fitness_search_calls: int
    fitness_search_time_sec: float
    ref_search_calls: int
    minimax_ref_calls: int
    alphabeta_ref_calls: int
    ref_search_time_sec: float
    verification_search_calls: int
    verification_recursive_calls: int
    verification_search_time_sec: float
    actual_recursive_search_calls: int
    total_search_calls: int
    total_search_time_sec: float
    total_evaluation_time_sec: float


class FitnessEvaluator:
    """GA kromozomlarını yalıtılmış önbellekleme kullanarak Alpha-Beta genişletilen düğüm sayısı üzerinden değerlendirir."""

    def __init__(
        self,
        reference_algorithm: str = "auto",
        verify_best_move: bool = False,
    ) -> None:
        self._default_reference_algorithm = _validate_reference_algorithm(reference_algorithm)
        if not isinstance(verify_best_move, bool):
            raise ValueError(f"verify_best_move must be a bool, got {verify_best_move!r}.")
        self._default_verify_best_move = verify_best_move

        self._fitness_cache: dict[FitnessCacheKey, FitnessEvaluation] = {}
        self._ref_cache: dict[RefCacheKey, int] = {}

        self._fitness_cache_hits = 0
        self._fitness_cache_misses = 0
        self._ref_cache_hits = 0
        self._ref_cache_misses = 0

        self._fitness_search_calls = 0
        self._fitness_search_time_sec = 0.0
        self._ref_search_calls = 0
        self._minimax_ref_calls = 0
        self._alphabeta_ref_calls = 0
        self._ref_search_time_sec = 0.0
        self._verification_search_calls = 0
        self._verification_recursive_calls = 0
        self._verification_search_time_sec = 0.0
        self._total_evaluation_time_sec = 0.0

    @staticmethod
    def resolve_reference_algorithm(depth: int, reference_algorithm: str = "auto") -> str:
        """'auto' seçeneğini somut referans çözücüye ('minimax' veya 'alphabeta_raw') çözümler."""
        valid_depth = _validate_positive_int(depth, "depth")
        valid_alg = _validate_reference_algorithm(reference_algorithm)
        if valid_alg == "minimax":
            return "minimax"
        if valid_alg == "alphabeta":
            return "alphabeta_raw"
        # Derinlik 4'e kadar tam Minimax, daha derin aramalarda sıralamasız ham Alpha-Beta referans alınır
        return "minimax" if valid_depth <= 4 else "alphabeta_raw"

    def _get_reference_score(
        self,
        board_key: ExactBoardKey,
        game: ConnectFourGame,
        depth: int,
        resolved_ref_alg: str,
    ) -> int:
        ref_key: RefCacheKey = (board_key, depth, resolved_ref_alg)
        if ref_key in self._ref_cache:
            self._ref_cache_hits += 1
            return self._ref_cache[ref_key]

        self._ref_cache_misses += 1
        ref_game = game.clone()
        if resolved_ref_alg == "minimax":
            ref_result = minimax_search(ref_game, depth=depth)
            self._minimax_ref_calls += 1
        else:
            ref_result = alphabeta_search(ref_game, depth=depth, move_orderer=None)
            self._alphabeta_ref_calls += 1

        self._ref_search_calls += 1
        self._ref_search_time_sec += ref_result.stats.elapsed_time
        self._ref_cache[ref_key] = ref_result.best_score
        return ref_result.best_score

    def evaluate(
        self,
        chromosome: Chromosome,
        positions: Sequence[PositionSpec | ConnectFourGame],
        depth: int,
        *,
        reference_algorithm: str | None = None,
        verify_best_move: bool | None = None,
    ) -> FitnessEvaluation:
        """Bir kromozomu verilen derinlikte pozisyonlar üzerinde değerlendirip negatif ortalama genişletilen düğüm sayısını döndürür."""
        eval_start = time.perf_counter()

        if not isinstance(chromosome, Chromosome):
            raise TypeError(f"chromosome must be a Chromosome instance, got {type(chromosome).__name__}.")
        valid_depth = _validate_positive_int(depth, "depth")

        alg_choice = (
            self._default_reference_algorithm
            if reference_algorithm is None
            else _validate_reference_algorithm(reference_algorithm)
        )
        resolved_ref_alg = self.resolve_reference_algorithm(valid_depth, alg_choice)

        if verify_best_move is None:
            should_verify_move = self._default_verify_best_move
        elif isinstance(verify_best_move, bool):
            should_verify_move = verify_best_move
        else:
            raise ValueError(f"verify_best_move must be a bool, got {verify_best_move!r}.")

        prepared_positions, dataset_fp = _prepare_positions(positions)

        # Aynalama yapmadan tam gen vektörü ve veri seti parmak izi ile önbellek anahtarı oluşturulur
        exact_genes = chromosome.to_vector()
        cache_key: FitnessCacheKey = (
            exact_genes,
            dataset_fp,
            valid_depth,
            resolved_ref_alg,
            should_verify_move,
        )
        if cache_key in self._fitness_cache:
            self._fitness_cache_hits += 1
            self._total_evaluation_time_sec += time.perf_counter() - eval_start
            return self._fitness_cache[cache_key]

        self._fitness_cache_misses += 1
        weights = chromosome.to_weights()
        orderer = create_weighted_orderer(weights)

        total_expanded = 0
        total_visited = 0
        total_evaluated = 0
        total_cutoffs = 0
        search_time_sum = 0.0

        for pos_idx, (board_key, pos_game) in enumerate(prepared_positions):
            ref_score = self._get_reference_score(board_key, pos_game, valid_depth, resolved_ref_alg)
            root_player = pos_game.get_current_player()
            legal_moves = pos_game.get_legal_moves()

            search_game = pos_game.clone()
            result = alphabeta_search(search_game, depth=valid_depth, move_orderer=orderer)

            self._fitness_search_calls += 1
            self._fitness_search_time_sec += result.stats.elapsed_time
            search_time_sum += result.stats.elapsed_time

            # Arama Eşdeğerliği (Search Equivalence) kontrolü: hamle sıralaması skoru değiştirmemelidir
            if result.best_score != ref_score:
                raise RuntimeError(
                    f"Search Equivalence violation at position index {pos_idx} (depth={valid_depth}, "
                    f"ref_alg={resolved_ref_alg}): got best_score={result.best_score}, expected {ref_score}."
                )

            if result.best_move is None or result.best_move not in legal_moves:
                raise RuntimeError(
                    f"Invalid best_move={result.best_move!r} at position index {pos_idx}; "
                    f"expected one of legal moves {legal_moves}."
                )

            if should_verify_move:
                move_score, extra_checks, extra_recursive, extra_time = _verify_chosen_move_score(
                    game=pos_game,
                    chosen_move=result.best_move,
                    depth=valid_depth,
                    root_player=root_player,
                    orderer=orderer,
                )
                self._verification_search_calls += extra_checks
                self._verification_recursive_calls += extra_recursive
                self._verification_search_time_sec += extra_time
                if move_score != ref_score:
                    raise RuntimeError(
                        f"Optimal move verification failed at position index {pos_idx} "
                        f"(move={result.best_move}, depth={valid_depth}): "
                        f"child value={move_score}, expected {ref_score}."
                    )

            # Genişletilen iç düğüm sayısı = ziyaret edilen toplam düğüm - yaprakta değerlendirilen düğüm
            expanded = result.stats.visited_nodes - result.stats.evaluated_nodes
            total_expanded += expanded
            total_visited += result.stats.visited_nodes
            total_evaluated += result.stats.evaluated_nodes
            total_cutoffs += result.stats.cutoffs

        n_pos = len(prepared_positions)
        mean_expanded = total_expanded / n_pos
        mean_visited = total_visited / n_pos
        evaluation = FitnessEvaluation(
            chromosome=chromosome,
            fitness=-mean_expanded,
            mean_expanded_nodes=mean_expanded,
            total_expanded_nodes=total_expanded,
            mean_visited_nodes=mean_visited,
            mean_evaluated_nodes=total_evaluated / n_pos,
            mean_cutoffs=total_cutoffs / n_pos,
            search_time_sec=search_time_sum,
            depth=valid_depth,
            num_positions=n_pos,
            reference_algorithm=resolved_ref_alg,
            verified_best_move=should_verify_move,
            secondary_fitness=-mean_visited,
            normalized_multi_depth=False,
            depths=(valid_depth,),
            per_depth_mean_expanded={valid_depth: mean_expanded},
        )

        self._fitness_cache[cache_key] = evaluation
        self._total_evaluation_time_sec += time.perf_counter() - eval_start
        return evaluation

    def evaluate_multi_depth(
        self,
        chromosome: Chromosome,
        positions: Sequence[PositionSpec | ConnectFourGame],
        depths: Sequence[int],
        *,
        depth_weights: Sequence[float] | None = None,
        reference_algorithm: str | None = None,
        verify_best_move: bool | None = None,
    ) -> FitnessEvaluation:
        """Derinlikler boyunca genişletilen düğüm sayısını minimize eden deneysel Normalize Çok Derinlikli Uygunluk.

        Sığ ve derin ağaçların adil katkı sağlaması için her derinlikteki ortalama genişletilen düğüm sayısı,
        aynı derinlikteki DEFAULT_WEIGHTS ortalama genişletilen düğüm sayısına bölünerek normalize edilir;
        `secondary_fitness` ise yalnızca eşitlik bozma (tie-breaking) amacıyla normalize ziyaret edilen düğümleri kullanır.
        """
        if isinstance(depths, (str, bytes)) or not isinstance(depths, Sequence) or len(depths) == 0:
            raise ValueError("depths must be a non-empty sequence of positive integers.")
        valid_depths = tuple(_validate_positive_int(d, f"depths[{idx}]") for idx, d in enumerate(depths))
        if len(set(valid_depths)) != len(valid_depths):
            raise ValueError(f"depths must not contain duplicates, got {valid_depths}.")

        if depth_weights is None:
            weights_tuple = tuple(1.0 / len(valid_depths) for _ in valid_depths)
        else:
            if isinstance(depth_weights, (str, bytes)) or not isinstance(depth_weights, Sequence):
                raise ValueError("depth_weights must be a sequence of positive numbers.")
            if len(depth_weights) != len(valid_depths):
                raise ValueError("depth_weights length must match depths length.")
            raw_w = [_validate_finite_number(w, f"depth_weights[{i}]") for i, w in enumerate(depth_weights)]
            if any(w <= 0.0 for w in raw_w):
                raise ValueError("All depth_weights must be strictly positive (> 0.0).")
            total_w = sum(raw_w)
            weights_tuple = tuple(w / total_w for w in raw_w)

        default_chrom = Chromosome.from_weights(DEFAULT_WEIGHTS, bounds=chromosome.bounds)
        norm_expanded_sum = 0.0
        norm_visited_sum = 0.0
        weighted_expanded_sum = 0.0
        weighted_visited_sum = 0.0
        weighted_evaluated_sum = 0.0
        weighted_cutoffs_sum = 0.0
        total_expanded_sum = 0
        search_time_sum = 0.0
        per_depth_exp: dict[int, float] = {}
        ref_algs: list[str] = []
        verified_all = True
        num_pos = 0

        for d, w in zip(valid_depths, weights_tuple):
            base_ev = self.evaluate(
                default_chrom,
                positions,
                depth=d,
                reference_algorithm=reference_algorithm,
                verify_best_move=verify_best_move,
            )
            ev = self.evaluate(
                chromosome,
                positions,
                depth=d,
                reference_algorithm=reference_algorithm,
                verify_best_move=verify_best_move,
            )
            # DEFAULT_WEIGHTS taban çizgisine göre oranlama yapılarak derinlikler arası ölçek farkı giderilir
            ratio_exp = (
                ev.mean_expanded_nodes / base_ev.mean_expanded_nodes
                if base_ev.mean_expanded_nodes > 0.0
                else 1.0
            )
            ratio_vis = (
                ev.mean_visited_nodes / base_ev.mean_visited_nodes
                if base_ev.mean_visited_nodes > 0.0
                else 1.0
            )
            norm_expanded_sum += w * ratio_exp
            norm_visited_sum += w * ratio_vis
            weighted_expanded_sum += w * ev.mean_expanded_nodes
            weighted_visited_sum += w * ev.mean_visited_nodes
            weighted_evaluated_sum += w * ev.mean_evaluated_nodes
            weighted_cutoffs_sum += w * ev.mean_cutoffs
            total_expanded_sum += ev.total_expanded_nodes
            search_time_sum += ev.search_time_sec
            per_depth_exp[d] = ev.mean_expanded_nodes
            ref_algs.append(ev.reference_algorithm)
            verified_all = verified_all and ev.verified_best_move
            num_pos = ev.num_positions

        return FitnessEvaluation(
            chromosome=chromosome,
            fitness=-norm_expanded_sum,
            mean_expanded_nodes=weighted_expanded_sum,
            total_expanded_nodes=total_expanded_sum,
            mean_visited_nodes=weighted_visited_sum,
            mean_evaluated_nodes=weighted_evaluated_sum,
            mean_cutoffs=weighted_cutoffs_sum,
            search_time_sec=search_time_sum,
            depth=max(valid_depths),
            num_positions=num_pos,
            reference_algorithm=",".join(dict.fromkeys(ref_algs)),
            verified_best_move=verified_all,
            secondary_fitness=-norm_visited_sum,
            normalized_multi_depth=True,
            depths=valid_depths,
            per_depth_mean_expanded=per_depth_exp,
        )

    def evaluate_population_multi_depth(
        self,
        population: Sequence[Chromosome],
        positions: Sequence[PositionSpec | ConnectFourGame],
        depths: Sequence[int],
        *,
        depth_weights: Sequence[float] | None = None,
        reference_algorithm: str | None = None,
        verify_best_move: bool | None = None,
    ) -> list[FitnessEvaluation]:
        """Bir popülasyondaki her kromozomu Normalize Çok Derinlikli Uygunluk ile değerlendirir."""
        if isinstance(population, (str, bytes)) or not isinstance(population, Sequence) or len(population) == 0:
            raise ValueError("population must be a non-empty sequence of Chromosome instances.")
        return [
            self.evaluate_multi_depth(
                chromosome=chrom,
                positions=positions,
                depths=depths,
                depth_weights=depth_weights,
                reference_algorithm=reference_algorithm,
                verify_best_move=verify_best_move,
            )
            for chrom in population
        ]

    def evaluate_population(
        self,
        population: Sequence[Chromosome],
        positions: Sequence[PositionSpec | ConnectFourGame],
        depth: int,
        *,
        reference_algorithm: str | None = None,
        verify_best_move: bool | None = None,
    ) -> list[FitnessEvaluation]:
        """Bir popülasyondaki her kromozomu değerlendirir ve hizalı FitnessEvaluation nesneleri döndürür."""
        if isinstance(population, (str, bytes)) or not isinstance(population, Sequence) or len(population) == 0:
            raise ValueError("population must be a non-empty sequence of Chromosome instances.")
        return [
            self.evaluate(
                chromosome=chrom,
                positions=positions,
                depth=depth,
                reference_algorithm=reference_algorithm,
                verify_best_move=verify_best_move,
            )
            for chrom in population
        ]

    def get_stats(self) -> EvaluatorStats:
        """Önbellek isabet/ıska sayılarının, ayrı arama sayaçlarının ve sürelerin anlık özetini döndürür."""
        total_calls = (
            self._fitness_search_calls + self._ref_search_calls + self._verification_search_calls
        )
        actual_recursive_calls = (
            self._fitness_search_calls + self._ref_search_calls + self._verification_recursive_calls
        )
        total_search_time = (
            self._fitness_search_time_sec + self._ref_search_time_sec + self._verification_search_time_sec
        )
        return EvaluatorStats(
            fitness_cache_hits=self._fitness_cache_hits,
            fitness_cache_misses=self._fitness_cache_misses,
            ref_cache_hits=self._ref_cache_hits,
            ref_cache_misses=self._ref_cache_misses,
            fitness_search_calls=self._fitness_search_calls,
            fitness_search_time_sec=self._fitness_search_time_sec,
            ref_search_calls=self._ref_search_calls,
            minimax_ref_calls=self._minimax_ref_calls,
            alphabeta_ref_calls=self._alphabeta_ref_calls,
            ref_search_time_sec=self._ref_search_time_sec,
            verification_search_calls=self._verification_search_calls,
            verification_recursive_calls=self._verification_recursive_calls,
            verification_search_time_sec=self._verification_search_time_sec,
            actual_recursive_search_calls=actual_recursive_calls,
            total_search_calls=total_calls,
            total_search_time_sec=total_search_time,
            total_evaluation_time_sec=self._total_evaluation_time_sec,
        )

    def clear_cache(self) -> None:
        """Kümülatif istatistikleri koruyarak hem uygunluk hem de referans skor önbelleklerini temizler."""
        self._fitness_cache.clear()
        self._ref_cache.clear()


def evaluate_chromosome(
    chromosome: Chromosome,
    positions: Sequence[PositionSpec | ConnectFourGame],
    depth: int,
    *,
    reference_algorithm: str = "auto",
    verify_best_move: bool = False,
) -> FitnessEvaluation:
    """Yeni bir FitnessEvaluator ile tek bir kromozomu değerlendirmek için kolaylık yardımcısı."""
    evaluator = FitnessEvaluator(
        reference_algorithm=reference_algorithm,
        verify_best_move=verify_best_move,
    )
    return evaluator.evaluate(chromosome, positions, depth)
