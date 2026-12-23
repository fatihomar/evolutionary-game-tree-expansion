"""EvoSearch AI için birleşik tek-yapılandırma kıyaslama çalıştırıcısı (Aşama 9).

Takım arkadaşlarının hiçbir modülünü değiştirmeden ``src.game``, ``src.search`` ve
``src.ga`` genel API'lerini sarmalar. Tüm hazırlık işlemleri (ağırlık yükleme,
sıralayıcı kurulumu, ``game.clone()``) ve arama sonrası metrik çıkarımı kesin
olarak arama zamanlayıcısının (``SearchStats.elapsed_time``) dışında yürütülür.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import statistics
import subprocess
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
from src.ga import load_weights
from src.game import ConnectFourGame
from src.search import (
    DEFAULT_WEIGHTS,
    WIN_SCORE,
    MoveOrderer,
    MoveOrderingWeights,
    SearchResult,
    SearchStats,
    alphabeta_search,
    center_first_orderer,
    create_weighted_orderer,
    evaluate_board,
    evaluate_terminal,
    minimax_search,
)

ALGORITHMS: Final[tuple[str, ...]] = (
    "minimax",
    "alphabeta_default",
    "random_ordering",
    "center_first",
    "handcrafted",
    "ga_frozen",
)

DETERMINISTIC_NON_GA_ALGORITHMS: Final[frozenset[str]] = frozenset(
    {"minimax", "alphabeta_default", "center_first", "handcrafted"}
)
GA_ALGORITHMS: Final[frozenset[str]] = frozenset({"ga_frozen"})

FROZEN_GA_TRAINING_SEED: Final[int] = 101
FROZEN_GA_WEIGHTS_RELPATH: Final[Path] = Path("artifacts") / "member3_ga" / "ga_final_weights.json"
EXPECTED_FROZEN_GA_VECTOR: Final[tuple[float, ...]] = (
    17195.594165393486,
    4688.04324278663,
    41.46942025028256,
    156.91390350562668,
    19.183168887888815,
    104.45691857686528,
    -2406.4598739873322,
)

ROW_FIELDNAMES: Final[tuple[str, ...]] = (
    "run_id",
    "position_id",
    "phase",
    "algorithm",
    "depth",
    "seed",
    "ordering_seed",
    "training_seed",
    "repeat",
    "best_move",
    "best_score",
    "visited_nodes",
    "evaluated_nodes",
    "expanded_nodes",
    "cutoffs",
    "elapsed_ms",
)

CORRECTNESS_FIELDNAMES: Final[tuple[str, ...]] = (
    "run_id",
    "position_id",
    "phase",
    "algorithm",
    "depth",
    "ordering_seed",
    "training_seed",
    "reference_score",
    "reference_move",
    "actual_score",
    "actual_move",
    "score_matches_minimax",
    "move_matches_minimax",
    "move_is_legal",
    "move_is_optimal",
    "verified_move_score",
)

OVERHEAD_FIELDNAMES: Final[tuple[str, ...]] = (
    "run_id",
    "algorithm",
    "depth",
    "ordering_seed",
    "training_seed",
    "num_positions",
    "repeats",
    "ordering_calls_total",
    "ordering_calls_per_pos",
    "median_ordering_total_ms",
    "median_ordering_ms_per_pos",
    "is_diagnostic_estimate",
)

DEFAULT_SMOKE_DATASET_RELPATH: Final[Path] = Path("results") / "datasets" / "dev_positions_6.json"
DEFAULT_FULL_DATASET_RELPATH: Final[Path] = Path("results") / "datasets" / "test_positions_60.json"
DEFAULT_SMOKE_OUTPUT_DIR: Final[Path] = Path("results") / "smoke"
DEFAULT_FULL_OUTPUT_DIR: Final[Path] = Path("results") / "runs"

DEFAULT_SMOKE_DEPTHS: Final[tuple[int, ...]] = (2, 3)
DEFAULT_SMOKE_RANDOM_SEEDS: Final[tuple[int, ...]] = (7001, 7002)
DEFAULT_SMOKE_REPEATS: Final[int] = 2
DEFAULT_SMOKE_MAX_POSITIONS: Final[int] = 3

DEFAULT_FULL_DEPTHS: Final[tuple[int, ...]] = (3, 4)
DEFAULT_FULL_RANDOM_SEEDS: Final[tuple[int, ...]] = (
    7001,
    7002,
    7003,
    7004,
    7005,
    7006,
    7007,
    7008,
    7009,
    7010,
)
DEFAULT_FULL_REPEATS: Final[int] = 5


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _validate_strict_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int (not bool), got {value!r}.")
    return value


def _validate_positive_int(value: object, label: str) -> int:
    valid = _validate_strict_int(value, label)
    if valid < 1:
        raise ValueError(f"{label} must be >= 1, got {valid}.")
    return valid


def load_frozen_ga_weights(
    weights_path: str | Path | None = None,
    *,
    verify_documented_d2_seed101: bool = True,
) -> MoveOrderingWeights:
    """Varsayılan yedeklere düşmeden src.ga.load_weights aracılığıyla dondurulmuş 7 ağırlıklı GA vektörünü yükler."""
    path = Path(weights_path) if weights_path is not None else _default_repo_root() / FROZEN_GA_WEIGHTS_RELPATH
    weights = load_weights(path)
    vec = weights.to_vector()
    if len(vec) != 7:
        raise ValueError(f"Expected exactly 7 GA weights, got {len(vec)}.")
    if verify_documented_d2_seed101 and vec != EXPECTED_FROZEN_GA_VECTOR:
        raise ValueError(
            "Loaded frozen GA weights do not match documented Stage 8.D D2 (seed=101) weights."
        )
    return weights


def derive_position_ordering_seed(ordering_seed: int, position_id: str, depth: int) -> int:
    """Her (pozisyon, derinlik) çifti için deterministik olarak bağımsız bir RNG tohumu türetir."""
    valid_seed = _validate_strict_int(ordering_seed, "ordering_seed")
    valid_depth = _validate_positive_int(depth, "depth")
    digest = hashlib.sha256(f"{valid_seed}:{position_id}:{valid_depth}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def make_seeded_random_orderer(rng_seed: int) -> MoveOrderer:
    """Geçerli hamlelerin bir kopyasını karıştırmak için yerel random.Random örneği kullanan bir MoveOrderer oluşturur."""
    valid_seed = _validate_strict_int(rng_seed, "rng_seed")
    rng = random.Random(valid_seed)

    def _random_orderer(game: ConnectFourGame, legal_moves: list[int]) -> list[int]:
        _ = game
        shuffled = list(legal_moves)
        rng.shuffle(shuffled)
        return shuffled

    return _random_orderer


def compute_expanded_nodes(stats: SearchStats) -> int:
    """Genişletilen iç düğüm sayısını hesaplar: visited_nodes - evaluated_nodes.

    Hem src/search/minimax.py hem de src/search/alphabeta.py içinde ziyaret edilen
    her düğüm ya sonlanır/depth==0'a ulaşır (evaluated_nodes artar) ya da geçerli
    çocuklarını genişletir. Bu nedenle expanded_nodes = visited_nodes - evaluated_nodes >= 0 olur.
    """
    expanded = stats.visited_nodes - stats.evaluated_nodes
    if expanded < 0:
        raise ValueError(
            f"Invalid SearchStats invariant: visited_nodes ({stats.visited_nodes}) < "
            f"evaluated_nodes ({stats.evaluated_nodes})."
        )
    return expanded


@dataclass(frozen=True)
class ExperimentRow:
    """Kesin tohum ayrımıyla tek bir arama yürütmesi ölçüm satırı."""

    run_id: str
    position_id: str
    phase: str
    algorithm: str
    depth: int
    seed: int | None
    ordering_seed: int | None
    training_seed: int | None
    repeat: int
    best_move: int | None
    best_score: int
    visited_nodes: int
    evaluated_nodes: int
    expanded_nodes: int
    cutoffs: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "position_id": self.position_id,
            "phase": self.phase,
            "algorithm": self.algorithm,
            "depth": self.depth,
            "seed": "" if self.seed is None else self.seed,
            "ordering_seed": "" if self.ordering_seed is None else self.ordering_seed,
            "training_seed": "" if self.training_seed is None else self.training_seed,
            "repeat": self.repeat,
            "best_move": "" if self.best_move is None else self.best_move,
            "best_score": self.best_score,
            "visited_nodes": self.visited_nodes,
            "evaluated_nodes": self.evaluated_nodes,
            "expanded_nodes": self.expanded_nodes,
            "cutoffs": self.cutoffs,
            "elapsed_ms": round(self.elapsed_ms, 6),
        }


@dataclass(frozen=True)
class SingleRunOutcome:
    """Yapılandırılmış ExperimentRow ile özgün SearchResult nesnesini birleştiren tam sonuç."""

    row: ExperimentRow
    search_result: SearchResult


def build_move_orderer(
    algorithm: str,
    *,
    position_id: str,
    depth: int,
    ordering_seed: int | None = None,
    ga_weights: MoveOrderingWeights | None = None,
) -> MoveOrderer | None:
    """Bir algoritma için MoveOrderer nesnesini kesinlikle arama zamanlaması dışında oluşturur."""
    if algorithm == "minimax":
        return None
    if algorithm == "alphabeta_default":
        return None
    if algorithm == "random_ordering":
        if ordering_seed is None:
            raise ValueError("random_ordering requires an explicit integer ordering_seed.")
        derived_seed = derive_position_ordering_seed(ordering_seed, position_id, depth)
        return make_seeded_random_orderer(derived_seed)
    if algorithm == "center_first":
        return center_first_orderer
    if algorithm == "handcrafted":
        return create_weighted_orderer(DEFAULT_WEIGHTS)
    if algorithm == "ga_frozen":
        weights = ga_weights if ga_weights is not None else load_frozen_ga_weights()
        return create_weighted_orderer(weights)
    raise ValueError(f"Unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}.")


def run_single_configuration(
    game: ConnectFourGame,
    *,
    algorithm: str,
    depth: int,
    run_id: str,
    position_id: str,
    phase: str,
    repeat: int = 1,
    ordering_seed: int | None = None,
    training_seed: int | None = None,
    ga_weights: MoveOrderingWeights | None = None,
    precomputed_orderer: MoveOrderer | None = None,
) -> SingleRunOutcome:
    """Tek bir arama yapılandırmasını ``game.clone()`` üzerinde çalıştırır ve standart metrikleri toplar.

    Zamanlama ve tohum semantiği notları:
    - ``game.clone()``, ağırlık yükleme, sıralayıcı oluşturma ve sonradan yapılan
      kontroller arama zamanlamasının DIŞINDA gerçekleşir.
    - ``SearchStats.elapsed_time`` (saniye cinsinden) ``alphabeta_search`` içindeki
      hamle sıralama süresini zaten kapsar; tam olarak bir kez milisaniyeye çevrilir.
    - Deterministik ve GA-dışı yöntemler asla yapay tohum almaz (tüm tohum alanları
      ``None`` kalır). ``ordering_seed`` yalnızca ``random_ordering`` için;
      ``training_seed`` ise yalnızca GA yapılandırmaları için kullanılır.
    """
    if not isinstance(game, ConnectFourGame):
        raise TypeError(f"game must be ConnectFourGame, got {type(game).__name__}.")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}.")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"run_id must be a non-empty string, got {run_id!r}.")
    if not isinstance(position_id, str) or not position_id.strip():
        raise ValueError(f"position_id must be a non-empty string, got {position_id!r}.")
    if not isinstance(phase, str) or not phase.strip():
        raise ValueError(f"phase must be a non-empty string, got {phase!r}.")

    valid_depth = _validate_positive_int(depth, "depth")
    valid_repeat = _validate_positive_int(repeat, "repeat")

    # Tohum ayrımı kuralı: rastgele sıralama için ordering_seed, GA için training_seed zorunludur
    resolved_ordering_seed: int | None = None
    resolved_training_seed: int | None = None
    resolved_seed: int | None = None

    if algorithm == "random_ordering":
        if ordering_seed is None:
            raise ValueError("random_ordering requires ordering_seed (int).")
        if training_seed is not None:
            raise ValueError("random_ordering must not receive a training_seed.")
        resolved_ordering_seed = _validate_strict_int(ordering_seed, "ordering_seed")
        resolved_seed = resolved_ordering_seed
    elif algorithm in GA_ALGORITHMS:
        if ordering_seed is not None:
            raise ValueError(f"{algorithm} is deterministic at inference and must not receive ordering_seed.")
        resolved_training_seed = (
            FROZEN_GA_TRAINING_SEED
            if training_seed is None
            else _validate_strict_int(training_seed, "training_seed")
        )
        resolved_seed = resolved_training_seed
    else:
        if ordering_seed is not None:
            raise ValueError(f"{algorithm} is deterministic and must not receive a synthetic ordering_seed.")
        if training_seed is not None:
            raise ValueError(f"{algorithm} is not a trained GA method and must not receive training_seed.")

    # Sıralayıcıyı ve oyun kopyasını kesinlikle arama zamanlamasının dışında hazırla
    if algorithm == "random_ordering":
        if precomputed_orderer is not None:
            raise ValueError("Do not pass precomputed_orderer for random_ordering; each run seeds a fresh RNG.")
        orderer = build_move_orderer(
            algorithm,
            position_id=position_id,
            depth=valid_depth,
            ordering_seed=resolved_ordering_seed,
        )
    elif precomputed_orderer is not None:
        orderer = precomputed_orderer
    else:
        orderer = build_move_orderer(
            algorithm,
            position_id=position_id,
            depth=valid_depth,
            ga_weights=ga_weights,
        )

    cloned_game = game.clone()

    # Aramayı çalıştır (SearchStats.elapsed_time saniye cinsindendir ve sıralama maliyetini içerir)
    if algorithm == "minimax":
        result = minimax_search(cloned_game, depth=valid_depth)
    else:
        result = alphabeta_search(cloned_game, depth=valid_depth, move_orderer=orderer)

    # Metrikleri arama zamanlaması dışında çıkar; saniyeden milisaniyeye yalnızca bir kez çevir
    stats: SearchStats = result.stats
    expanded_nodes = compute_expanded_nodes(stats)
    elapsed_ms = stats.elapsed_time * 1000.0

    row = ExperimentRow(
        run_id=run_id,
        position_id=position_id,
        phase=phase,
        algorithm=algorithm,
        depth=valid_depth,
        seed=resolved_seed,
        ordering_seed=resolved_ordering_seed,
        training_seed=resolved_training_seed,
        repeat=valid_repeat,
        best_move=result.best_move,
        best_score=result.best_score,
        visited_nodes=stats.visited_nodes,
        evaluated_nodes=stats.evaluated_nodes,
        expanded_nodes=expanded_nodes,
        cutoffs=stats.cutoffs,
        elapsed_ms=elapsed_ms,
    )
    return SingleRunOutcome(row=row, search_result=result)


def run_single_position_spec(
    position: BenchmarkPosition,
    *,
    algorithm: str,
    depth: int,
    run_id: str,
    repeat: int = 1,
    ordering_seed: int | None = None,
    training_seed: int | None = None,
    ga_weights: MoveOrderingWeights | None = None,
    precomputed_orderer: MoveOrderer | None = None,
) -> SingleRunOutcome:
    """Bir BenchmarkPosition üzerinde run_single_configuration çalıştıran kolaylık sarmalayıcısı."""
    if not isinstance(position, BenchmarkPosition):
        raise TypeError(f"position must be BenchmarkPosition, got {type(position).__name__}.")
    game = position.to_game()
    return run_single_configuration(
        game,
        algorithm=algorithm,
        depth=depth,
        run_id=run_id,
        position_id=position.position_id,
        phase=position.phase,
        repeat=repeat,
        ordering_seed=ordering_seed,
        training_seed=training_seed,
        ga_weights=ga_weights,
        precomputed_orderer=precomputed_orderer,
    )


class EquivalenceViolationError(RuntimeError):
    """Bir arama sonucu Minimax değer denkliğini veya hamle optimalliğini ihlal ettiğinde fırlatılır."""


@dataclass(frozen=True)
class ComparisonVerification:
    """Minimax'a karşı değer denkliğinin ve seçilen hamle optimalliğinin bağımsız doğrulaması."""

    position_id: str
    algorithm: str
    depth: int
    ordering_seed: int | None
    training_seed: int | None
    reference_score: int
    reference_move: int | None
    actual_score: int
    actual_move: int | None
    score_matches_minimax: bool
    move_matches_minimax: bool
    move_is_legal: bool
    move_is_optimal: bool
    verified_move_score: int | None


def _alphabeta_fixed_root_perspective(
    game: ConnectFourGame,
    remaining_depth: int,
    alpha: int,
    beta: int,
    is_maximizing: bool,
    root_player: int,
) -> int:
    """Turlar boyunca ``root_player`` perspektifini sabit tutan Fail-Soft Alpha-Beta.

    Yalnızca genel ``src.search`` API'lerini kullanarak ``src/ga/fitness.py`` içinde
    kurulan sabit-kök perspektifi mantığını yansıtır. ``evaluate_board`` kasıtlı
    olarak asimetrik olduğundan (``THREE_WEIGHT=10`` vs ``OPP_THREE_WEIGHT=12``),
    rakip perspektifinden doğrudan ``minimax_search(child, depth - 1)`` çağırmak
    kök oyuncunun puanına temiz biçimde işaret değiştirerek dönmez.
    """
    if game.is_terminal():
        return evaluate_terminal(game, root_player, remaining_depth)
    if remaining_depth == 0:
        return evaluate_board(game, root_player)

    legal_moves = center_first_orderer(game, game.get_legal_moves())

    if is_maximizing:
        best_val: int | None = None
        for col in legal_moves:
            game.make_move(col)
            try:
                val = _alphabeta_fixed_root_perspective(
                    game, remaining_depth - 1, alpha, beta, False, root_player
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
            val = _alphabeta_fixed_root_perspective(
                game, remaining_depth - 1, alpha, beta, True, root_player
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


def evaluate_move_from_fixed_root(
    game: ConnectFourGame,
    chosen_move: int,
    depth: int,
    root_player: int | None = None,
) -> int:
    """Bir aday hamleyi ``depth`` derinliğinde ``root_player`` sabit perspektifinden değerlendirir.

    ``game`` nesnesini değiştirmeden ``src/ga/fitness.py::_verify_chosen_move_score``
    ile aynı derinliğe göre ayarlanmış terminal puanlama ve sabit-kök perspektifi
    semantiğini izler.
    """
    valid_depth = _validate_positive_int(depth, "depth")
    if game.is_terminal():
        raise ValueError("Cannot evaluate a candidate move on an already terminal game state.")
    legal_moves = game.get_legal_moves()
    if chosen_move not in legal_moves:
        raise ValueError(f"chosen_move={chosen_move!r} is not in legal_moves={legal_moves}.")

    fixed_root = game.get_current_player() if root_player is None else root_player
    child = game.clone()
    child.make_move(chosen_move)

    if child.is_terminal():
        return evaluate_terminal(child, fixed_root, valid_depth - 1)
    if valid_depth == 1:
        return evaluate_board(child, fixed_root)

    # Derinliğe göre ayarlanmış terminal puanları kapsayacak genişlikte başlangıç alpha-beta sınırı
    bound = WIN_SCORE + valid_depth + 1
    return _alphabeta_fixed_root_perspective(
        child,
        remaining_depth=valid_depth - 1,
        alpha=-bound,
        beta=bound,
        is_maximizing=False,
        root_player=fixed_root,
    )


def verify_outcome_against_minimax(
    game: ConnectFourGame,
    outcome: SingleRunOutcome,
    minimax_outcome: SingleRunOutcome,
    *,
    raise_on_failure: bool = True,
) -> ComparisonVerification:
    """Arama zamanlaması dışında değer denkliğini ve hamle optimalliğini doğrular.

    - ``outcome.row.best_score == minimax_outcome.row.best_score`` koşulunu zorunlu tutar.
    - ``move_matches_minimax`` alanını bağımsız olarak kaydeder (eşitlik durumlarında
      farklı ama eşit derecede optimal bir hamle meşru olarak seçilebilir).
    - ``best_move`` Minimax'tan farklı olduğunda hamlenin geçerliliğini ve
      ``minimax_outcome.row.best_score`` ile eşleşen kesin sabit-kök optimalliğini doğrular.
    - ``raise_on_failure`` True iken herhangi bir değer uyuşmazlığı, geçersiz hamle veya
      optimal olmayan hamlede tam tanılama bağlamıyla ``EquivalenceViolationError`` fırlatır.
    """
    row = outcome.row
    ref = minimax_outcome.row
    if row.depth != ref.depth:
        raise ValueError(
            f"Cannot compare outcomes at different depths: {row.algorithm} depth={row.depth} vs "
            f"minimax depth={ref.depth}."
        )

    score_matches = row.best_score == ref.best_score
    move_matches = row.best_move == ref.best_move

    if game.is_terminal():
        move_is_legal = row.best_move is None
        verified_score: int | None = ref.best_score if move_is_legal else None
        move_is_optimal = move_is_legal and score_matches
    else:
        legal_moves = game.get_legal_moves()
        move_is_legal = row.best_move is not None and row.best_move in legal_moves
        if not move_is_legal:
            verified_score = None
            move_is_optimal = False
        elif move_matches:
            verified_score = ref.best_score
            move_is_optimal = True
        else:
            assert row.best_move is not None
            verified_score = evaluate_move_from_fixed_root(
                game,
                chosen_move=row.best_move,
                depth=row.depth,
                root_player=game.get_current_player(),
            )
            move_is_optimal = verified_score == ref.best_score

    verification = ComparisonVerification(
        position_id=row.position_id,
        algorithm=row.algorithm,
        depth=row.depth,
        ordering_seed=row.ordering_seed,
        training_seed=row.training_seed,
        reference_score=ref.best_score,
        reference_move=ref.best_move,
        actual_score=row.best_score,
        actual_move=row.best_move,
        score_matches_minimax=score_matches,
        move_matches_minimax=move_matches,
        move_is_legal=move_is_legal,
        move_is_optimal=move_is_optimal,
        verified_move_score=verified_score,
    )

    if raise_on_failure and (not score_matches or not move_is_legal or not move_is_optimal):
        raise EquivalenceViolationError(
            f"Search comparison failed for position_id={row.position_id!r}, "
            f"algorithm={row.algorithm!r}, depth={row.depth}, "
            f"ordering_seed={row.ordering_seed!r}, training_seed={row.training_seed!r}: "
            f"actual_score={row.best_score} (ref={ref.best_score}), "
            f"actual_move={row.best_move!r} (ref_move={ref.best_move!r}, "
            f"legal={move_is_legal}, verified_move_score={verified_score!r})."
        )

    return verification


@dataclass(frozen=True)
class RunnerSpec:
    """Dengeli kıyaslama rotasyonundaki tek bir somut çalıştırıcı kaydı."""

    spec_id: str
    algorithm: str
    ordering_seed: int | None = None
    training_seed: int | None = None
    ga_weights: MoveOrderingWeights | None = None


def build_runner_specs(
    *,
    algorithms: Sequence[str] = ALGORITHMS,
    random_seeds: Sequence[int] = DEFAULT_SMOKE_RANDOM_SEEDS,
    ga_weights: MoveOrderingWeights | None = None,
    ga_training_seed: int = FROZEN_GA_TRAINING_SEED,
) -> list[RunnerSpec]:
    """Algoritmaları ve rastgele sıralama tohumlarını somut RunnerSpec kayıtlarına genişletir."""
    specs: list[RunnerSpec] = []
    seen_algos: set[str] = set()
    for algo in algorithms:
        if algo not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {algo!r}; expected one of {ALGORITHMS}.")
        if algo in seen_algos:
            raise ValueError(f"Duplicate algorithm in list: {algo!r}.")
        seen_algos.add(algo)

        if algo == "random_ordering":
            if not random_seeds:
                raise ValueError("random_ordering requires at least one ordering seed.")
            seen_seeds: set[int] = set()
            for raw_seed in random_seeds:
                seed = _validate_strict_int(raw_seed, "random_seed")
                if seed in seen_seeds:
                    raise ValueError(f"Duplicate random ordering seed: {seed}.")
                seen_seeds.add(seed)
                specs.append(
                    RunnerSpec(
                        spec_id=f"random_ordering_s{seed}",
                        algorithm="random_ordering",
                        ordering_seed=seed,
                        training_seed=None,
                    )
                )
        elif algo == "ga_frozen":
            weights = ga_weights if ga_weights is not None else load_frozen_ga_weights()
            t_seed = _validate_strict_int(ga_training_seed, "ga_training_seed")
            specs.append(
                RunnerSpec(
                    spec_id=f"ga_frozen_t{t_seed}",
                    algorithm="ga_frozen",
                    ordering_seed=None,
                    training_seed=t_seed,
                    ga_weights=weights,
                )
            )
        else:
            specs.append(
                RunnerSpec(
                    spec_id=algo,
                    algorithm=algo,
                    ordering_seed=None,
                    training_seed=None,
                )
            )
    return specs


def _safe_git_output(repo_root: Path, args: Sequence[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if completed.returncode == 0:
            return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _hash_experiments_source_tree(repo_root: Path) -> str:
    """Tüm src/experiments/*.py kaynak dosyaları üzerinden deterministik bir SHA-256 parmak izi hesaplar."""
    exp_dir = repo_root / "src" / "experiments"
    h = hashlib.sha256()
    if exp_dir.exists():
        for py_file in sorted(exp_dir.rglob("*.py")):
            rel = py_file.relative_to(repo_root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(py_file.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def collect_environment_metadata(repo_root: Path | None = None) -> dict[str, Any]:
    """Tekrarlanabilir Git, Python, paket ve donanım üstverilerini toplar (gizli bilgi içermez)."""
    root = repo_root if repo_root is not None else _default_repo_root()
    git_sha = _safe_git_output(root, ("rev-parse", "HEAD"))
    git_branch = _safe_git_output(root, ("rev-parse", "--abbrev-ref", "HEAD"))
    git_status_raw = _safe_git_output(root, ("status", "--short"))
    status_lines = git_status_raw.splitlines() if git_status_raw else []
    tracked_dirty_lines = [line for line in status_lines if not line.startswith("??")]
    untracked_count = sum(1 for line in status_lines if line.startswith("??"))
    diff_text = _safe_git_output(root, ("diff", "HEAD"))
    code_diff_sha256 = (
        hashlib.sha256(diff_text.encode("utf-8")).hexdigest() if diff_text else None
    )

    return {
        "git_sha": git_sha,
        "git_branch": git_branch,
        "git_tracked_dirty": bool(tracked_dirty_lines),
        "git_tracked_dirty_count": len(tracked_dirty_lines),
        "git_untracked_entries_count": untracked_count,
        "git_tracked_diff_sha256": code_diff_sha256,
        "experiments_code_sha256": _hash_experiments_source_tree(root),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "matplotlib": _package_version("matplotlib"),
            "pytest": _package_version("pytest"),
        },
    }


def measure_ordering_overhead_diagnostic(
    *,
    run_id: str,
    positions: Sequence[BenchmarkPosition],
    games: Sequence[ConnectFourGame],
    specs: Sequence[RunnerSpec],
    depth: int,
    repeats: int,
) -> list[dict[str, Any]]:
    """Saf move_orderer gerçek zaman (wall-clock) maliyetini ayrı bir tanılama geçişinde ölçer (yalnızca tahmin).

    raw_runs.csv içindeki birincil zamanlama bu tanılama geçişiyle ASLA değiştirilmez.
    """
    n = len(positions)
    rows: list[dict[str, Any]] = []

    for spec in specs:
        if spec.algorithm in ("minimax", "alphabeta_default"):
            rows.append(
                {
                    "run_id": run_id,
                    "algorithm": spec.algorithm,
                    "depth": depth,
                    "ordering_seed": "" if spec.ordering_seed is None else spec.ordering_seed,
                    "training_seed": "" if spec.training_seed is None else spec.training_seed,
                    "num_positions": n,
                    "repeats": repeats,
                    "ordering_calls_total": 0,
                    "ordering_calls_per_pos": 0.0,
                    "median_ordering_total_ms": 0.0,
                    "median_ordering_ms_per_pos": 0.0,
                    "is_diagnostic_estimate": True,
                }
            )
            continue

        def _one_pass() -> tuple[float, int]:
            ord_sec = 0.0
            ord_calls = 0
            for pos, game in zip(positions, games):
                base_orderer = build_move_orderer(
                    spec.algorithm,
                    position_id=pos.position_id,
                    depth=depth,
                    ordering_seed=spec.ordering_seed,
                    ga_weights=spec.ga_weights,
                )
                assert base_orderer is not None
                acc = [0.0, 0]

                def _timed_orderer(
                    state: ConnectFourGame,
                    legal: list[int],
                    _base: MoveOrderer = base_orderer,
                    _acc: list[Any] = acc,
                ) -> list[int]:
                    t0 = time.perf_counter()
                    ordered = _base(state, legal)
                    _acc[0] += time.perf_counter() - t0
                    _acc[1] += 1
                    return ordered

                alphabeta_search(game.clone(), depth=depth, move_orderer=_timed_orderer)
                ord_sec += acc[0]
                ord_calls += acc[1]
            return ord_sec, ord_calls

        # Isınma (warm-up) geçişi
        _, total_calls = _one_pass()
        pass_ms: list[float] = []
        for _ in range(repeats):
            gc.collect()
            sec, calls = _one_pass()
            if calls != total_calls:
                raise RuntimeError(
                    f"Non-deterministic ordering call count in overhead diagnostic for {spec.spec_id}: "
                    f"{calls} != {total_calls}."
                )
            pass_ms.append(sec * 1000.0)

        med_total_ms = statistics.median(pass_ms)
        rows.append(
            {
                "run_id": run_id,
                "algorithm": spec.algorithm,
                "depth": depth,
                "ordering_seed": "" if spec.ordering_seed is None else spec.ordering_seed,
                "training_seed": "" if spec.training_seed is None else spec.training_seed,
                "num_positions": n,
                "repeats": repeats,
                "ordering_calls_total": total_calls,
                "ordering_calls_per_pos": round(total_calls / n, 4),
                "median_ordering_total_ms": round(med_total_ms, 6),
                "median_ordering_ms_per_pos": round(med_total_ms / n, 6),
                "is_diagnostic_estimate": True,
            }
        )
    return rows


def _make_default_run_id(mode: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{mode}_{stamp}"


def run_fixed_depth_experiment(
    *,
    dataset_path: str | Path,
    output_dir: str | Path,
    depths: Sequence[int],
    random_seeds: Sequence[int],
    repeats: int,
    run_id: str | None = None,
    mode: str = "smoke",
    max_positions: int | None = None,
    algorithms: Sequence[str] = ALGORITHMS,
    ga_weights_path: str | Path | None = None,
    verify_documented_ga: bool = True,
    measure_overhead: bool = True,
    overhead_repeats: int | None = None,
    cli_command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Isınma, dengeli tekrarlar ve CSV/JSON günlükleriyle tekrarlanabilir sabit-derinlik kıyaslamasını yürütür."""
    t_overall = time.perf_counter()
    if mode not in ("smoke", "full", "custom"):
        raise ValueError(f"mode must be 'smoke', 'full', or 'custom', got {mode!r}.")
    valid_depths = tuple(_validate_positive_int(d, "depth") for d in depths)
    if not valid_depths or len(set(valid_depths)) != len(valid_depths):
        raise ValueError(f"depths must be a non-empty sequence of unique positive ints, got {depths!r}.")
    valid_repeats = _validate_positive_int(repeats, "repeats")
    valid_ov_repeats = valid_repeats if overhead_repeats is None else _validate_positive_int(
        overhead_repeats, "overhead_repeats"
    )

    repo_root = _default_repo_root()
    ds_path = Path(dataset_path)
    pos_set: BenchmarkPositionSet = load_position_set(ds_path)
    ds_file_sha = compute_file_sha256(ds_path)

    positions: tuple[BenchmarkPosition, ...]
    if max_positions is not None:
        valid_max = _validate_positive_int(max_positions, "max_positions")
        if valid_max > len(pos_set.positions):
            raise ValueError(
                f"max_positions ({valid_max}) exceeds dataset size ({len(pos_set.positions)})."
            )
        positions = pos_set.positions[:valid_max]
    else:
        positions = pos_set.positions

    weights_path = (
        Path(ga_weights_path)
        if ga_weights_path is not None
        else repo_root / FROZEN_GA_WEIGHTS_RELPATH
    )
    ga_weights = load_frozen_ga_weights(
        weights_path, verify_documented_d2_seed101=verify_documented_ga
    )
    ga_weights_sha = compute_file_sha256(weights_path)

    specs = build_runner_specs(
        algorithms=algorithms,
        random_seeds=random_seeds,
        ga_weights=ga_weights,
        ga_training_seed=FROZEN_GA_TRAINING_SEED,
    )

    resolved_run_id = run_id.strip() if run_id is not None and run_id.strip() else _make_default_run_id(mode)
    run_dir = Path(output_dir) / resolved_run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing run directory: {run_dir}. Choose a new --run-id."
        )
    run_dir.mkdir(parents=True, exist_ok=False)

    raw_csv_path = run_dir / "raw_runs.csv"
    corr_csv_path = run_dir / "correctness_checks.csv"
    overhead_csv_path = run_dir / "ordering_overhead_estimate.csv"
    meta_path = run_dir / "metadata.json"

    expected_rows = len(positions) * len(valid_depths) * len(specs) * valid_repeats
    started_utc = datetime.now(timezone.utc).isoformat()

    try:
        weights_rel_str = weights_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        weights_rel_str = weights_path.as_posix()
    try:
        ds_rel_str = ds_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        ds_rel_str = ds_path.as_posix()

    metadata: dict[str, Any] = {
        "run_id": resolved_run_id,
        "mode": mode,
        "status": "IN_PROGRESS",
        "started_utc": started_utc,
        "finished_utc": None,
        "command": list(cli_command) if cli_command is not None else list(sys.argv),
        "environment": collect_environment_metadata(repo_root),
        "dataset": {
            "path": ds_rel_str,
            "name": pos_set.name,
            "dataset_seed": pos_set.dataset_seed,
            "generation_policy": pos_set.generation_policy,
            "total_in_file": len(pos_set.positions),
            "positions_used": len(positions),
            "position_ids": [p.position_id for p in positions],
            "content_sha256": pos_set.content_sha256,
            "file_sha256": ds_file_sha,
        },
        "ga_weights": {
            "path": weights_rel_str,
            "training_seed": FROZEN_GA_TRAINING_SEED,
            "weights_vector": list(ga_weights.to_vector()),
            "file_sha256": ga_weights_sha,
        },
        "protocol": {
            "algorithms": list(algorithms),
            "runner_spec_ids": [s.spec_id for s in specs],
            "depths": list(valid_depths),
            "random_ordering_seeds": [s.ordering_seed for s in specs if s.algorithm == "random_ordering"],
            "warmup_passes_per_depth": 1,
            "timing_repeats": valid_repeats,
            "interleaved_rotation": True,
            "gc_collect_before_repeat": True,
            "measure_overhead_diagnostic": measure_overhead,
            "overhead_repeats": valid_ov_repeats if measure_overhead else 0,
        },
        "verification": {
            "expected_raw_rows": expected_rows,
            "actual_raw_rows": 0,
            "unique_keys_verified": False,
            "all_scores_match_minimax": False,
            "all_moves_legal_and_optimal": False,
            "move_agreement_with_minimax_count": 0,
            "total_comparisons": 0,
        },
        "outputs": {
            "raw_runs_csv": raw_csv_path.as_posix(),
            "correctness_checks_csv": corr_csv_path.as_posix(),
            "ordering_overhead_estimate_csv": overhead_csv_path.as_posix() if measure_overhead else None,
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # Oyunları ve yeniden kullanılabilir deterministik sıralayıcıları kesinlikle arama zamanlaması dışında önceden oluştur
    games = [pos.to_game() for pos in positions]
    static_orderers: dict[str, MoveOrderer | None] = {}
    for spec in specs:
        if spec.algorithm != "random_ordering":
            static_orderers[spec.spec_id] = build_move_orderer(
                spec.algorithm,
                position_id="static",
                depth=valid_depths[0],
                ga_weights=spec.ga_weights,
            )

    raw_rows: list[ExperimentRow] = []
    correctness_rows: list[dict[str, Any]] = []
    overhead_rows: list[dict[str, Any]] = []

    has_minimax = any(s.algorithm == "minimax" for s in specs)
    num_specs = len(specs)

    for depth in valid_depths:
        # 1. Isınma geçişi + deterministik kayıt ve Minimax doğrulaması (zamanlama tekrarları dışında)
        warmup_by_spec: dict[str, list[SingleRunOutcome]] = {}
        for spec in specs:
            outcomes: list[SingleRunOutcome] = []
            for pos, game in zip(positions, games):
                out = run_single_configuration(
                    game,
                    algorithm=spec.algorithm,
                    depth=depth,
                    run_id=resolved_run_id,
                    position_id=pos.position_id,
                    phase=pos.phase,
                    repeat=1,
                    ordering_seed=spec.ordering_seed,
                    training_seed=spec.training_seed,
                    ga_weights=spec.ga_weights,
                    precomputed_orderer=static_orderers.get(spec.spec_id),
                )
                outcomes.append(out)
            warmup_by_spec[spec.spec_id] = outcomes

        # Kesin doğruluk kontrolü için referans Minimax sonuçları
        if has_minimax:
            mm_outcomes = warmup_by_spec["minimax"]
        else:
            mm_outcomes = [
                run_single_configuration(
                    game,
                    algorithm="minimax",
                    depth=depth,
                    run_id=resolved_run_id,
                    position_id=pos.position_id,
                    phase=pos.phase,
                    repeat=1,
                )
                for pos, game in zip(positions, games)
            ]

        for spec in specs:
            for idx, (pos, game) in enumerate(zip(positions, games)):
                ver = verify_outcome_against_minimax(
                    game,
                    warmup_by_spec[spec.spec_id][idx],
                    mm_outcomes[idx],
                    raise_on_failure=True,
                )
                correctness_rows.append(
                    {
                        "run_id": resolved_run_id,
                        "position_id": ver.position_id,
                        "phase": pos.phase,
                        "algorithm": ver.algorithm,
                        "depth": ver.depth,
                        "ordering_seed": "" if ver.ordering_seed is None else ver.ordering_seed,
                        "training_seed": "" if ver.training_seed is None else ver.training_seed,
                        "reference_score": ver.reference_score,
                        "reference_move": "" if ver.reference_move is None else ver.reference_move,
                        "actual_score": ver.actual_score,
                        "actual_move": "" if ver.actual_move is None else ver.actual_move,
                        "score_matches_minimax": ver.score_matches_minimax,
                        "move_matches_minimax": ver.move_matches_minimax,
                        "move_is_legal": ver.move_is_legal,
                        "move_is_optimal": ver.move_is_optimal,
                        "verified_move_score": ""
                        if ver.verified_move_score is None
                        else ver.verified_move_score,
                    }
                )

        # 2. Dengeli dönüşümlü (interleaved) zamanlama tekrarları
        for rep in range(1, valid_repeats + 1):
            gc.collect()
            # Her tekrarda algoritma sırasını dairesel kaydırarak sistem yükü/önbellek yanlılığını dengeler
            shift = (rep - 1) % num_specs
            rotated_specs = specs[shift:] + specs[:shift]
            for spec in rotated_specs:
                ref_warmups = warmup_by_spec[spec.spec_id]
                for idx, (pos, game) in enumerate(zip(positions, games)):
                    out = run_single_configuration(
                        game,
                        algorithm=spec.algorithm,
                        depth=depth,
                        run_id=resolved_run_id,
                        position_id=pos.position_id,
                        phase=pos.phase,
                        repeat=rep,
                        ordering_seed=spec.ordering_seed,
                        training_seed=spec.training_seed,
                        ga_weights=spec.ga_weights,
                        precomputed_orderer=static_orderers.get(spec.spec_id),
                    )
                    # Deterministik alanların ısınma geçişiyle birebir eşleştiğini doğrula
                    ref_row = ref_warmups[idx].row
                    cur_row = out.row
                    if (
                        cur_row.best_move != ref_row.best_move
                        or cur_row.best_score != ref_row.best_score
                        or cur_row.visited_nodes != ref_row.visited_nodes
                        or cur_row.evaluated_nodes != ref_row.evaluated_nodes
                        or cur_row.expanded_nodes != ref_row.expanded_nodes
                        or cur_row.cutoffs != ref_row.cutoffs
                    ):
                        raise EquivalenceViolationError(
                            f"Non-deterministic repeat detected for {spec.spec_id}, "
                            f"position={pos.position_id}, depth={depth}, repeat={rep}."
                        )
                    raw_rows.append(cur_row)

        # 3. İsteğe bağlı ayrı hamle sıralama ek yükü tanılama geçişi
        if measure_overhead:
            overhead_rows.extend(
                measure_ordering_overhead_diagnostic(
                    run_id=resolved_run_id,
                    positions=positions,
                    games=games,
                    specs=specs,
                    depth=depth,
                    repeats=valid_ov_repeats,
                )
            )

    # COMPLETED durumunu yazmadan önce kesin satır sayısını ve bileşik anahtar benzersizliğini doğrula
    seen_keys: set[tuple[Any, ...]] = set()
    for row in raw_rows:
        key = (
            row.run_id,
            row.position_id,
            row.algorithm,
            row.depth,
            row.ordering_seed,
            row.training_seed,
            row.repeat,
        )
        if key in seen_keys:
            raise RuntimeError(f"Duplicate measurement key detected: {key!r}.")
        seen_keys.add(key)

    if len(raw_rows) != expected_rows:
        raise RuntimeError(f"Row count mismatch: expected {expected_rows}, got {len(raw_rows)}.")

    with raw_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ROW_FIELDNAMES))
        writer.writeheader()
        for row in raw_rows:
            writer.writerow(row.to_dict())

    with corr_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CORRECTNESS_FIELDNAMES))
        writer.writeheader()
        writer.writerows(correctness_rows)

    if measure_overhead:
        with overhead_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(OVERHEAD_FIELDNAMES))
            writer.writeheader()
            writer.writerows(overhead_rows)

    total_comparisons = len(correctness_rows)
    move_matches = sum(1 for r in correctness_rows if r["move_matches_minimax"])
    all_scores_ok = all(r["score_matches_minimax"] for r in correctness_rows)
    all_moves_ok = all(r["move_is_legal"] and r["move_is_optimal"] for r in correctness_rows)

    metadata["status"] = "COMPLETED"
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["elapsed_wall_sec"] = round(time.perf_counter() - t_overall, 4)
    metadata["verification"] = {
        "expected_raw_rows": expected_rows,
        "actual_raw_rows": len(raw_rows),
        "unique_keys_verified": True,
        "all_scores_match_minimax": all_scores_ok,
        "all_moves_legal_and_optimal": all_moves_ok,
        "move_agreement_with_minimax_count": move_matches,
        "total_comparisons": total_comparisons,
    }
    metadata["outputs"]["raw_runs_bytes"] = raw_csv_path.stat().st_size
    metadata["outputs"]["correctness_checks_bytes"] = corr_csv_path.stat().st_size
    if measure_overhead:
        metadata["outputs"]["ordering_overhead_estimate_bytes"] = overhead_csv_path.stat().st_size

    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def run_multiseed_ga_evaluation(
    *,
    dataset_path: str | Path,
    weights_json_path: str | Path,
    output_dir: str | Path,
    depths: Sequence[int] = DEFAULT_FULL_DEPTHS,
    repeats: int = DEFAULT_FULL_REPEATS,
    run_id: str | None = None,
    max_positions: int | None = None,
    cli_command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Bağımsız olarak eğitilmiş birden fazla GA ağırlık vektörünü sabit test kümesinde ayrı olarak değerlendirir.

    Çoklu-tohum GA eğitim varyans analizini birincil ``ga_frozen`` kıyaslamasından
    tamamen ayrı tutarken, her modeli arama zamanlaması dışında Minimax'a karşı
    doğrulamaya devam eder.
    """
    t_overall = time.perf_counter()
    valid_depths = tuple(_validate_positive_int(d, "depth") for d in depths)
    if not valid_depths or len(set(valid_depths)) != len(valid_depths):
        raise ValueError(f"depths must be a non-empty sequence of unique positive ints, got {depths!r}.")
    valid_repeats = _validate_positive_int(repeats, "repeats")

    repo_root = _default_repo_root()
    ds_path = Path(dataset_path)
    pos_set: BenchmarkPositionSet = load_position_set(ds_path)
    ds_file_sha = compute_file_sha256(ds_path)

    positions = pos_set.positions[:max_positions] if max_positions is not None else pos_set.positions

    w_path = Path(weights_json_path)
    w_file_sha = compute_file_sha256(w_path)
    raw_models = json.loads(w_path.read_text(encoding="utf-8"))
    models_by_seed = raw_models.get("models_by_seed")
    if not isinstance(models_by_seed, dict) or not models_by_seed:
        raise ValueError(f"Invalid trained_weights JSON (missing 'models_by_seed'): {w_path}")

    specs: list[RunnerSpec] = []
    for seed_str in sorted(models_by_seed.keys(), key=lambda s: int(s)):
        entry = models_by_seed[seed_str]
        t_seed = _validate_strict_int(entry["training_seed"], "training_seed")
        weights = MoveOrderingWeights.from_vector(entry["weights_vector"])
        specs.append(
            RunnerSpec(
                spec_id=f"ga_trained_t{t_seed}",
                algorithm="ga_frozen",
                ordering_seed=None,
                training_seed=t_seed,
                ga_weights=weights,
            )
        )

    resolved_run_id = (
        run_id.strip() if run_id is not None and run_id.strip() else _make_default_run_id("multiseed_ga")
    )
    run_dir = Path(output_dir) / resolved_run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing run directory: {run_dir}. Choose a new --run-id."
        )
    run_dir.mkdir(parents=True, exist_ok=False)

    raw_csv_path = run_dir / "raw_runs.csv"
    corr_csv_path = run_dir / "correctness_checks.csv"
    meta_path = run_dir / "metadata.json"

    try:
        ds_rel_str = ds_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        ds_rel_str = ds_path.as_posix()
    try:
        w_rel_str = w_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        w_rel_str = w_path.as_posix()

    expected_rows = len(positions) * len(valid_depths) * len(specs) * valid_repeats
    started_utc = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "run_id": resolved_run_id,
        "mode": "multiseed_ga",
        "status": "IN_PROGRESS",
        "started_utc": started_utc,
        "finished_utc": None,
        "command": list(cli_command) if cli_command is not None else list(sys.argv),
        "environment": collect_environment_metadata(repo_root),
        "dataset": {
            "path": ds_rel_str,
            "name": pos_set.name,
            "dataset_seed": pos_set.dataset_seed,
            "positions_used": len(positions),
            "content_sha256": pos_set.content_sha256,
            "file_sha256": ds_file_sha,
        },
        "trained_models_source": {
            "path": w_rel_str,
            "file_sha256": w_file_sha,
            "training_seeds": [s.training_seed for s in specs],
            "num_models": len(specs),
        },
        "protocol": {
            "depths": list(valid_depths),
            "warmup_passes_per_depth": 1,
            "timing_repeats": valid_repeats,
            "interleaved_rotation": True,
            "gc_collect_before_repeat": True,
            "note": "Evaluates independently trained GA models separately from primary ga_frozen benchmark.",
        },
        "verification": {
            "expected_raw_rows": expected_rows,
            "actual_raw_rows": 0,
            "unique_keys_verified": False,
            "all_scores_match_minimax": False,
            "all_moves_legal_and_optimal": False,
            "move_agreement_with_minimax_count": 0,
            "total_comparisons": 0,
        },
        "outputs": {
            "raw_runs_csv": raw_csv_path.as_posix(),
            "correctness_checks_csv": corr_csv_path.as_posix(),
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    games = [pos.to_game() for pos in positions]
    static_orderers = {
        spec.spec_id: create_weighted_orderer(spec.ga_weights)
        for spec in specs
        if spec.ga_weights is not None
    }

    raw_rows: list[ExperimentRow] = []
    correctness_rows: list[dict[str, Any]] = []
    num_specs = len(specs)

    for depth in valid_depths:
        mm_outcomes = [
            run_single_configuration(
                game,
                algorithm="minimax",
                depth=depth,
                run_id=resolved_run_id,
                position_id=pos.position_id,
                phase=pos.phase,
                repeat=1,
            )
            for pos, game in zip(positions, games)
        ]

        warmup_by_spec: dict[str, list[SingleRunOutcome]] = {}
        for spec in specs:
            outcomes: list[SingleRunOutcome] = []
            for idx, (pos, game) in enumerate(zip(positions, games)):
                out = run_single_configuration(
                    game,
                    algorithm="ga_frozen",
                    depth=depth,
                    run_id=resolved_run_id,
                    position_id=pos.position_id,
                    phase=pos.phase,
                    repeat=1,
                    training_seed=spec.training_seed,
                    ga_weights=spec.ga_weights,
                    precomputed_orderer=static_orderers[spec.spec_id],
                )
                ver = verify_outcome_against_minimax(game, out, mm_outcomes[idx], raise_on_failure=True)
                correctness_rows.append(
                    {
                        "run_id": resolved_run_id,
                        "position_id": ver.position_id,
                        "phase": pos.phase,
                        "algorithm": "ga_trained_seed",
                        "depth": ver.depth,
                        "ordering_seed": "",
                        "training_seed": spec.training_seed,
                        "reference_score": ver.reference_score,
                        "reference_move": "" if ver.reference_move is None else ver.reference_move,
                        "actual_score": ver.actual_score,
                        "actual_move": "" if ver.actual_move is None else ver.actual_move,
                        "score_matches_minimax": ver.score_matches_minimax,
                        "move_matches_minimax": ver.move_matches_minimax,
                        "move_is_legal": ver.move_is_legal,
                        "move_is_optimal": ver.move_is_optimal,
                        "verified_move_score": ""
                        if ver.verified_move_score is None
                        else ver.verified_move_score,
                    }
                )
                outcomes.append(out)
            warmup_by_spec[spec.spec_id] = outcomes

        for rep in range(1, valid_repeats + 1):
            gc.collect()
            shift = (rep - 1) % num_specs
            rotated_specs = specs[shift:] + specs[:shift]
            for spec in rotated_specs:
                ref_warmups = warmup_by_spec[spec.spec_id]
                for idx, (pos, game) in enumerate(zip(positions, games)):
                    out = run_single_configuration(
                        game,
                        algorithm="ga_frozen",
                        depth=depth,
                        run_id=resolved_run_id,
                        position_id=pos.position_id,
                        phase=pos.phase,
                        repeat=rep,
                        training_seed=spec.training_seed,
                        ga_weights=spec.ga_weights,
                        precomputed_orderer=static_orderers[spec.spec_id],
                    )
                    ref_row = ref_warmups[idx].row
                    cur_row = out.row
                    if (
                        cur_row.best_move != ref_row.best_move
                        or cur_row.best_score != ref_row.best_score
                        or cur_row.visited_nodes != ref_row.visited_nodes
                        or cur_row.evaluated_nodes != ref_row.evaluated_nodes
                        or cur_row.expanded_nodes != ref_row.expanded_nodes
                        or cur_row.cutoffs != ref_row.cutoffs
                    ):
                        raise EquivalenceViolationError(
                            f"Non-deterministic repeat for {spec.spec_id} at {pos.position_id}, depth={depth}."
                        )
                    # Çoklu-tohum satırlarını birincil 'ga_frozen' sonuçlarından ayrı tutmak için algoritmayı 'ga_trained_seed' olarak etiketle
                    raw_rows.append(
                        ExperimentRow(
                            run_id=cur_row.run_id,
                            position_id=cur_row.position_id,
                            phase=cur_row.phase,
                            algorithm="ga_trained_seed",
                            depth=cur_row.depth,
                            seed=cur_row.training_seed,
                            ordering_seed=None,
                            training_seed=cur_row.training_seed,
                            repeat=cur_row.repeat,
                            best_move=cur_row.best_move,
                            best_score=cur_row.best_score,
                            visited_nodes=cur_row.visited_nodes,
                            evaluated_nodes=cur_row.evaluated_nodes,
                            expanded_nodes=cur_row.expanded_nodes,
                            cutoffs=cur_row.cutoffs,
                            elapsed_ms=cur_row.elapsed_ms,
                        )
                    )

    seen_keys: set[tuple[Any, ...]] = set()
    for row in raw_rows:
        key = (
            row.run_id,
            row.position_id,
            row.algorithm,
            row.depth,
            row.training_seed,
            row.repeat,
        )
        if key in seen_keys:
            raise RuntimeError(f"Duplicate measurement key detected: {key!r}.")
        seen_keys.add(key)

    if len(raw_rows) != expected_rows:
        raise RuntimeError(f"Row count mismatch: expected {expected_rows}, got {len(raw_rows)}.")

    with raw_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ROW_FIELDNAMES))
        writer.writeheader()
        for row in raw_rows:
            writer.writerow(row.to_dict())

    with corr_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CORRECTNESS_FIELDNAMES))
        writer.writeheader()
        writer.writerows(correctness_rows)

    metadata["status"] = "COMPLETED"
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["elapsed_wall_sec"] = round(time.perf_counter() - t_overall, 4)
    metadata["verification"] = {
        "expected_raw_rows": expected_rows,
        "actual_raw_rows": len(raw_rows),
        "unique_keys_verified": True,
        "all_scores_match_minimax": all(r["score_matches_minimax"] for r in correctness_rows),
        "all_moves_legal_and_optimal": all(
            r["move_is_legal"] and r["move_is_optimal"] for r in correctness_rows
        ),
        "move_agreement_with_minimax_count": sum(1 for r in correctness_rows if r["move_matches_minimax"]),
        "total_comparisons": len(correctness_rows),
    }
    metadata["outputs"]["raw_runs_bytes"] = raw_csv_path.stat().st_size
    metadata["outputs"]["correctness_checks_bytes"] = corr_csv_path.stat().st_size

    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run reproducible Stage 9 Connect Four search benchmarks. "
            "Defaults to a safe, bounded smoke run on 3 dev positions."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full", "custom", "multiseed_ga"),
        default="smoke",
        help="Preset mode: 'smoke' (safe default), 'full' (60 test positions), or 'multiseed_ga'.",
    )
    parser.add_argument(
        "--weights-json",
        type=Path,
        default=None,
        help="Path to trained_weights.json (required for --mode multiseed_ga).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to frozen position set JSON (defaults to dev_positions_6.json in smoke, test_positions_60.json in full).",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="Maximum number of positions to run from the dataset (default: 3 in smoke, all in full).",
    )
    parser.add_argument(
        "--depths",
        type=int,
        nargs="+",
        default=None,
        help="Search depths to evaluate (default: 2 3 in smoke; 3 4 in full).",
    )
    parser.add_argument(
        "--random-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Ordering seeds for random_ordering (default: 7001 7002 in smoke; 7001..7010 in full).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Number of balanced interleaved timing repeats per depth (default: 2 in smoke; 5 in full).",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALGORITHMS,
        default=list(ALGORITHMS),
        help="Algorithms to include (default: all 6).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base output directory (default: results/smoke in smoke; results/runs in full).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Unique run identifier subdirectory name (must not already exist).",
    )
    parser.add_argument(
        "--skip-overhead",
        action="store_true",
        help="Skip the separate diagnostic move-ordering overhead pass.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Duman (smoke), tam sabit-derinlik ve çoklu-tohum GA kıyaslamaları için CLI giriş noktası."""
    args = _build_arg_parser().parse_args(argv)
    cli_cmd = (
        ["python", "-m", "src.experiments.runner", *list(argv)]
        if argv is not None
        else ["python", "-m", "src.experiments.runner", *sys.argv[1:]]
    )

    if args.mode == "multiseed_ga":
        if args.weights_json is None:
            raise ValueError("--mode multiseed_ga requires --weights-json <path to trained_weights.json>.")
        dataset = args.dataset if args.dataset is not None else DEFAULT_FULL_DATASET_RELPATH
        depths = tuple(args.depths) if args.depths is not None else DEFAULT_FULL_DEPTHS
        repeats = args.repeats if args.repeats is not None else DEFAULT_FULL_REPEATS
        output_dir = args.output_dir if args.output_dir is not None else DEFAULT_FULL_OUTPUT_DIR
        summary = run_multiseed_ga_evaluation(
            dataset_path=dataset,
            weights_json_path=args.weights_json,
            output_dir=output_dir,
            depths=depths,
            repeats=repeats,
            run_id=args.run_id,
            max_positions=args.max_positions,
            cli_command=cli_cmd,
        )
        print(json.dumps(summary, indent=2))
        return

    is_full = args.mode == "full"

    dataset = args.dataset if args.dataset is not None else (
        DEFAULT_FULL_DATASET_RELPATH if is_full else DEFAULT_SMOKE_DATASET_RELPATH
    )
    max_positions = args.max_positions if args.max_positions is not None else (
        None if is_full else DEFAULT_SMOKE_MAX_POSITIONS
    )
    depths = tuple(args.depths) if args.depths is not None else (
        DEFAULT_FULL_DEPTHS if is_full else DEFAULT_SMOKE_DEPTHS
    )
    random_seeds = tuple(args.random_seeds) if args.random_seeds is not None else (
        DEFAULT_FULL_RANDOM_SEEDS if is_full else DEFAULT_SMOKE_RANDOM_SEEDS
    )
    repeats = args.repeats if args.repeats is not None else (
        DEFAULT_FULL_REPEATS if is_full else DEFAULT_SMOKE_REPEATS
    )
    output_dir = args.output_dir if args.output_dir is not None else (
        DEFAULT_FULL_OUTPUT_DIR if is_full else DEFAULT_SMOKE_OUTPUT_DIR
    )

    summary = run_fixed_depth_experiment(
        dataset_path=dataset,
        output_dir=output_dir,
        depths=depths,
        random_seeds=random_seeds,
        repeats=repeats,
        run_id=args.run_id,
        mode=args.mode,
        max_positions=max_positions,
        algorithms=tuple(args.algorithms),
        measure_overhead=not args.skip_overhead,
        cli_command=cli_cmd,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
