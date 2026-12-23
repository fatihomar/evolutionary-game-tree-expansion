"""Connect Four pozisyon üretimi, taktik analiz ve sızıntısız (leakage-free) veri seti ayrımı."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from src.game import COLS, PLAYER_1, PLAYER_2, ROWS, ConnectFourGame, GameEngineError
from src.search import alphabeta_search, center_first_orderer, extract_move_features

from .chromosome import _validate_finite_number, _validate_positive_int, _validate_rng

MAX_NON_TERMINAL_PLY: Final[int] = ROWS * COLS - 1
PHASE_NAMES: Final[tuple[str, ...]] = ("early", "midgame", "late")
SPLIT_NAMES: Final[tuple[str, ...]] = ("train", "validation", "test")
GENERATION_POLICIES: Final[tuple[str, ...]] = ("heuristic_random", "mixed")

DEFAULT_PHASE_RANGES: Final[dict[str, tuple[int, int]]] = {
    "early": (2, 7),
    "midgame": (8, 18),
    "late": (19, 28),
}

DEFAULT_SPLIT_SIZES: Final[dict[str, int]] = {
    "train": 18,
    "validation": 12,
    "test": 18,
}

CanonicalKey = tuple[int, tuple[tuple[int, ...], ...]]


def _validate_non_negative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be an integer >= 0, got {value!r}.")
    return value


def _validate_unit_interval(value: object, label: str) -> float:
    num = _validate_finite_number(value, label)
    if not (0.0 <= num <= 1.0):
        raise ValueError(f"{label} must be within [0.0, 1.0], got {num}.")
    return num


def _validate_player_const(player: object, label: str = "starting_player") -> int:
    if isinstance(player, bool) or not isinstance(player, int) or player not in (PLAYER_1, PLAYER_2):
        raise ValueError(f"{label} must be PLAYER_1 ({PLAYER_1}) or PLAYER_2 ({PLAYER_2}), got {player!r}.")
    return player


def validate_phase_ranges(
    phase_ranges: Mapping[str, tuple[int, int]],
) -> dict[str, tuple[int, int]]:
    """early, midgame ve late aşamaları için aşama -> (min_ply, max_ply) eşlemesini doğrular."""
    if not isinstance(phase_ranges, Mapping):
        raise ValueError("phase_ranges must be a mapping of phase name to (min_ply, max_ply).")
    if set(phase_ranges.keys()) != set(PHASE_NAMES):
        raise ValueError(f"phase_ranges keys must be exactly {PHASE_NAMES}, got {tuple(phase_ranges.keys())}.")

    validated: dict[str, tuple[int, int]] = {}
    for phase in PHASE_NAMES:
        bounds = phase_ranges[phase]
        if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence) or len(bounds) != 2:
            raise ValueError(f"phase_ranges['{phase}'] must be a (min_ply, max_ply) pair, got {bounds!r}.")
        low, high = bounds[0], bounds[1]
        if isinstance(low, bool) or not isinstance(low, int) or isinstance(high, bool) or not isinstance(high, int):
            raise ValueError(f"phase_ranges['{phase}'] bounds must be strict ints, got {bounds!r}.")
        if low < 1 or high > MAX_NON_TERMINAL_PLY or low > high:
            raise ValueError(
                f"phase_ranges['{phase}'] must satisfy 1 <= min_ply <= max_ply <= {MAX_NON_TERMINAL_PLY}, "
                f"got ({low}, {high})."
            )
        validated[phase] = (low, high)
    return validated


def canonical_board_key(game: ConnectFourGame) -> CanonicalKey:
    """Veri seti tekilleştirmesi için aynalamaya dayanıklı (mirror-invariant) kanonik tahta anahtarı döndürür.

    Yatay aynalama (col <-> COLS - 1 - col) YALNIZCA Train, Validation ve Test bölümleri
    arasındaki simetrik veri sızıntısını önlemek için kullanılır. Deterministik 0..6 eşitlik
    bozma nedeniyle aynalanmış pozisyonların arama maliyeti farklı olabileceğinden GA Uygunluk
    Önbelleğinde pozisyonları birleştirmek için KULLANILMAMALIDIR.
    """
    grid = game.get_board_copy()
    player = game.get_current_player()
    normal_grid = tuple(tuple(row) for row in grid)
    mirrored_grid = tuple(tuple(reversed(row)) for row in grid)
    # Orijinal ve yatay aynalanmış tahta arasından sözlük sırasında küçük olanı seçerek tek temsil üret
    return min((player, normal_grid), (player, mirrored_grid))


def analyze_position_tactics(game: ConnectFourGame) -> tuple[bool, bool, bool]:
    """Yasal hamleler arasında anında kazanma, anında bloklama veya hediye tuzağı (gift trap) olup olmadığını tespit eder."""
    if game.is_terminal():
        return (False, False, False)

    has_win = False
    has_block = False
    has_gift = False
    for col in game.get_legal_moves():
        f0, f1, _, _, _, _, f6 = extract_move_features(game, col)
        if f0 > 0:
            has_win = True
        if f1 > 0:
            has_block = True
        if f6 > 0:
            has_gift = True
    return (has_win, has_block, has_gift)


def _replay_non_terminal_game(starting_player: int, moves: Sequence[int]) -> ConnectFourGame:
    """Hamle dizisini yeniden oynatır; her hamleyi ve oluşan oyunun bitmemiş (non-terminal) olduğunu doğrular."""
    valid_player = _validate_player_const(starting_player, "starting_player")
    if isinstance(moves, (str, bytes)) or not isinstance(moves, Sequence):
        raise ValueError("moves must be a sequence of column integers.")

    game = ConnectFourGame(starting_player=valid_player)
    for step_idx, col in enumerate(moves):
        if isinstance(col, bool) or not isinstance(col, int):
            raise ValueError(f"moves[{step_idx}] must be an integer column, got {col!r}.")
        if game.is_terminal():
            raise ValueError(f"Move sequence reached terminal state early before step {step_idx}.")
        try:
            game.make_move(col)
        except GameEngineError as exc:
            raise ValueError(f"Illegal move at moves[{step_idx}]={col}: {exc}") from exc

    if game.is_terminal():
        raise ValueError("Position move sequence results in a terminal game state.")
    return game


@dataclass(frozen=True)
class PositionSpec:
    """Bitmemiş tek bir Connect Four pozisyonunun tekrarlanabilir belirtimi."""

    position_id: str
    split: str
    phase: str
    starting_player: int
    moves: tuple[int, ...]
    source_game_id: int
    current_player: int
    has_immediate_win: bool
    has_immediate_block: bool
    has_gift_trap: bool

    def __post_init__(self) -> None:
        if not isinstance(self.position_id, str) or not self.position_id.strip():
            raise ValueError(f"position_id must be a non-empty string, got {self.position_id!r}.")
        if self.split not in SPLIT_NAMES:
            raise ValueError(f"split must be one of {SPLIT_NAMES}, got {self.split!r}.")
        if self.phase not in PHASE_NAMES:
            raise ValueError(f"phase must be one of {PHASE_NAMES}, got {self.phase!r}.")
        _validate_player_const(self.starting_player, "starting_player")
        _validate_player_const(self.current_player, "current_player")
        _validate_non_negative_int(self.source_game_id, "source_game_id")

        for flag_name, flag_val in (
            ("has_immediate_win", self.has_immediate_win),
            ("has_immediate_block", self.has_immediate_block),
            ("has_gift_trap", self.has_gift_trap),
        ):
            if not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a bool, got {flag_val!r}.")

        game = _replay_non_terminal_game(self.starting_player, self.moves)
        if game.get_current_player() != self.current_player:
            raise ValueError(
                f"current_player ({self.current_player}) does not match replayed game ({game.get_current_player()})."
            )
        actual_tactics = analyze_position_tactics(game)
        declared_tactics = (self.has_immediate_win, self.has_immediate_block, self.has_gift_trap)
        if actual_tactics != declared_tactics:
            raise ValueError(
                f"Tactical flags {declared_tactics} do not match actual position tactics {actual_tactics}."
            )

        object.__setattr__(self, "moves", tuple(self.moves))

    @property
    def move_count(self) -> int:
        return len(self.moves)

    def to_game(self) -> ConnectFourGame:
        """Bu pozisyon için yeni bir ConnectFourGame örneği oluşturur."""
        return _replay_non_terminal_game(self.starting_player, self.moves)

    def canonical_key(self) -> CanonicalKey:
        """Bu pozisyonun aynalamaya dayanıklı kanonik anahtarını hesaplar."""
        return canonical_board_key(self.to_game())

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_id": self.position_id,
            "split": self.split,
            "phase": self.phase,
            "starting_player": self.starting_player,
            "moves": list(self.moves),
            "source_game_id": self.source_game_id,
            "current_player": self.current_player,
            "has_immediate_win": self.has_immediate_win,
            "has_immediate_block": self.has_immediate_block,
            "has_gift_trap": self.has_gift_trap,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PositionSpec:
        if not isinstance(data, Mapping):
            raise ValueError("PositionSpec JSON entry must be a mapping.")
        required_keys = {
            "position_id",
            "split",
            "phase",
            "starting_player",
            "moves",
            "source_game_id",
            "current_player",
            "has_immediate_win",
            "has_immediate_block",
            "has_gift_trap",
        }
        missing = required_keys - set(data.keys())
        if missing:
            raise ValueError(f"PositionSpec JSON missing required fields: {sorted(missing)}.")

        raw_moves = data["moves"]
        if isinstance(raw_moves, (str, bytes)) or not isinstance(raw_moves, Sequence):
            raise ValueError("PositionSpec JSON 'moves' must be a list of column integers.")

        return cls(
            position_id=data["position_id"],
            split=data["split"],
            phase=data["phase"],
            starting_player=data["starting_player"],
            moves=tuple(raw_moves),
            source_game_id=data["source_game_id"],
            current_player=data["current_player"],
            has_immediate_win=data["has_immediate_win"],
            has_immediate_block=data["has_immediate_block"],
            has_gift_trap=data["has_gift_trap"],
        )


@dataclass(frozen=True)
class SplitStats:
    """Tek bir veri seti bölümü için dağılım istatistikleri."""

    total_positions: int
    phase_counts: dict[str, int]
    player_counts: dict[int, int]
    tactical_counts: dict[str, int]


@dataclass(frozen=True)
class DatasetStats:
    """train, validation ve test bölümleri genelindeki dağılım istatistikleri."""

    train: SplitStats
    validation: SplitStats
    test: SplitStats
    total_positions: int


def summarize_split(positions: Sequence[PositionSpec]) -> SplitStats:
    """Bir bölüm için aşama, aktif oyuncu ve taktik özellik sayılarını hesaplar."""
    phase_counts = {phase: 0 for phase in PHASE_NAMES}
    player_counts = {PLAYER_1: 0, PLAYER_2: 0}
    tactical_counts = {
        "immediate_win": 0,
        "immediate_block": 0,
        "gift_trap": 0,
    }

    for pos in positions:
        phase_counts[pos.phase] += 1
        player_counts[pos.current_player] += 1
        if pos.has_immediate_win:
            tactical_counts["immediate_win"] += 1
        if pos.has_immediate_block:
            tactical_counts["immediate_block"] += 1
        if pos.has_gift_trap:
            tactical_counts["gift_trap"] += 1

    return SplitStats(
        total_positions=len(positions),
        phase_counts=phase_counts,
        player_counts=player_counts,
        tactical_counts=tactical_counts,
    )


@dataclass(frozen=True)
class PositionDataset:
    """Ayrılmış Train, Validation ve Test Connect Four pozisyon veri setleri."""

    dataset_seed: int
    train: tuple[PositionSpec, ...]
    validation: tuple[PositionSpec, ...]
    test: tuple[PositionSpec, ...]
    phase_ranges: dict[str, tuple[int, int]]
    tactical_bias: float

    def __post_init__(self) -> None:
        if isinstance(self.dataset_seed, bool) or not isinstance(self.dataset_seed, int):
            raise ValueError(f"dataset_seed must be a strict int, got {self.dataset_seed!r}.")
        validate_phase_ranges(self.phase_ranges)
        _validate_unit_interval(self.tactical_bias, "tactical_bias")

        for split_name, items in (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        ):
            for idx, item in enumerate(items):
                if not isinstance(item, PositionSpec):
                    raise TypeError(f"{split_name}[{idx}] must be PositionSpec.")
                if item.split != split_name:
                    raise ValueError(f"{split_name}[{idx}] has mismatched split={item.split!r}.")

        self.verify_no_leakage()

    def all_positions(self) -> tuple[PositionSpec, ...]:
        return self.train + self.validation + self.test

    def get_split(self, split: str) -> tuple[PositionSpec, ...]:
        if split == "train":
            return self.train
        if split == "validation":
            return self.validation
        if split == "test":
            return self.test
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLIT_NAMES}.")

    def verify_no_leakage(self) -> None:
        """Yinelenen tahta olmadığını, yatay aynalı kopya bulunmadığını ve kaynak oyunların benzersiz olduğunu doğrular."""
        seen_keys: set[CanonicalKey] = set()
        seen_games: set[int] = set()
        seen_ids: set[str] = set()

        for pos in self.all_positions():
            if pos.position_id in seen_ids:
                raise ValueError(f"Duplicate position_id detected: {pos.position_id!r}.")
            seen_ids.add(pos.position_id)

            if pos.source_game_id in seen_games:
                raise ValueError(
                    f"Data leakage detected: multiple positions extracted from source_game_id={pos.source_game_id}."
                )
            seen_games.add(pos.source_game_id)

            key = pos.canonical_key()
            if key in seen_keys:
                raise ValueError(
                    f"Data leakage or duplicate/mirrored position detected for {pos.position_id!r}."
                )
            seen_keys.add(key)

    def summarize(self) -> DatasetStats:
        return DatasetStats(
            train=summarize_split(self.train),
            validation=summarize_split(self.validation),
            test=summarize_split(self.test),
            total_positions=len(self.all_positions()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_seed": self.dataset_seed,
            "tactical_bias": self.tactical_bias,
            "phase_ranges": {k: list(v) for k, v in self.phase_ranges.items()},
            "train": [pos.to_dict() for pos in self.train],
            "validation": [pos.to_dict() for pos in self.validation],
            "test": [pos.to_dict() for pos in self.test],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PositionDataset:
        if not isinstance(data, Mapping):
            raise ValueError("Dataset JSON root must be a mapping.")
        required = {"dataset_seed", "tactical_bias", "phase_ranges", "train", "validation", "test"}
        missing = required - set(data.keys())
        if missing:
            raise ValueError(f"Dataset JSON missing required fields: {sorted(missing)}.")

        raw_phases = data["phase_ranges"]
        if not isinstance(raw_phases, Mapping):
            raise ValueError("Dataset JSON 'phase_ranges' must be a mapping.")
        parsed_phases = {
            k: (v[0], v[1]) if isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and len(v) == 2 else v
            for k, v in raw_phases.items()
        }

        return cls(
            dataset_seed=data["dataset_seed"],
            tactical_bias=data["tactical_bias"],
            phase_ranges=parsed_phases,  # type: ignore[arg-type]
            train=tuple(PositionSpec.from_dict(item) for item in data["train"]),
            validation=tuple(PositionSpec.from_dict(item) for item in data["validation"]),
            test=tuple(PositionSpec.from_dict(item) for item in data["test"]),
        )


def _select_simulation_move(
    game: ConnectFourGame,
    remaining_steps: int,
    tactical_bias: float,
    rng: random.Random,
) -> int:
    """Pozisyon üretimi sırasında gerçekçilik ile taktik çeşitliliği dengeleyerek yasal bir hamle seçer."""
    legal = game.get_legal_moves()
    if len(legal) == 1:
        return legal[0]

    features_by_col = {col: extract_move_features(game, col) for col in legal}

    # Kazanmayan hamleler mevcutken target_ply'a ulaşmadan oyunun erken bitmesini önle
    non_winning = [col for col in legal if features_by_col[col][0] == 0]
    pool = non_winning if non_winning else legal

    if len(pool) == 1 or rng.random() >= tactical_bias:
        return rng.choice(pool)

    # Anlık görüntüden önceki son 1-2 hamlede doğal taktik tehditlerin/blokların açık kalmasına izin ver
    if remaining_steps <= 2 and rng.random() < 0.35:
        return rng.choice(pool)

    # Aksi halde acil tehditleri bloklamayı ve gerçekçi merkez/tehdit yapıları kurmayı tercih et
    blocking = [col for col in pool if features_by_col[col][1] == 1]
    if blocking and remaining_steps > 1:
        return rng.choice(blocking)

    safe_moves = [col for col in pool if features_by_col[col][6] == 0]
    candidates = safe_moves if safe_moves else pool

    weights: list[float] = []
    for col in candidates:
        _, _, center, three, two, opp_two, _ = features_by_col[col]
        score = 1.0 + 1.5 * center + 3.0 * three + 1.2 * two + 1.5 * opp_two
        weights.append(score)

    return rng.choices(candidates, weights=weights, k=1)[0]


def _allocate_phase_targets(count: int) -> list[str]:
    """Bir bölümün pozisyonlarını early, midgame ve late aşamalarına dengeli dağıtır."""
    targets: list[str] = []
    for idx in range(count):
        targets.append(PHASE_NAMES[idx % len(PHASE_NAMES)])
    return targets


def _pick_target_ply(
    low: int,
    high: int,
    desired_parity: int,
    rng: random.Random,
) -> int:
    """İstenen pariteyi (0=PLAYER_1, 1=PLAYER_2) tercih ederek [low, high] aralığında bir ply seçer."""
    matching = [ply for ply in range(low, high + 1) if ply % 2 == desired_parity]
    if matching:
        return rng.choice(matching)
    return rng.randint(low, high)


def _select_alphabeta_noisy_move(
    game: ConnectFourGame,
    remaining_steps: int,
    step_idx: int,
    diverse_opening: bool,
    rng: random.Random,
) -> int:
    """Sığ ve gürültülü Alpha-Beta aramasıyla gerçekçi Connect Four hamleleri seçer."""
    legal = game.get_legal_moves()
    if len(legal) == 1:
        return legal[0]

    features_by_col = {col: extract_move_features(game, col) for col in legal}
    non_winning = [col for col in legal if features_by_col[col][0] == 0]
    pool = non_winning if non_winning else legal

    if len(pool) == 1:
        return pool[0]

    # İstendiğinde ilk 2-3 ply için çeşitli açılış keşfi yap
    if diverse_opening and step_idx < 3:
        return rng.choice(pool)

    # Anlık görüntüye yakın doğal taktik durumlara veya ara sıra keşfe izin ver
    epsilon = 0.35 if remaining_steps <= 2 else 0.22
    if rng.random() < epsilon:
        return rng.choice(pool)

    ab_depth = 2 if game.get_move_count() >= 4 else 1
    ab_res = alphabeta_search(game.clone(), depth=ab_depth, move_orderer=center_first_orderer)
    if ab_res.best_move is not None and ab_res.best_move in pool:
        return ab_res.best_move
    return rng.choice(pool)


def generate_dataset(
    train_size: int = DEFAULT_SPLIT_SIZES["train"],
    val_size: int = DEFAULT_SPLIT_SIZES["validation"],
    test_size: int = DEFAULT_SPLIT_SIZES["test"],
    dataset_seed: int = 42,
    phase_ranges: Mapping[str, tuple[int, int]] = DEFAULT_PHASE_RANGES,
    tactical_bias: float = 0.6,
    max_attempts: int = 5000,
    generation_policy: str = "heuristic_random",
    excluded_canonical_keys: AbstractSet[CanonicalKey] | None = None,
) -> PositionDataset:
    """Sızıntısız ve tekrarlanabilir Train, Validation ve Test Connect Four veri setleri üretir."""
    valid_train = _validate_non_negative_int(train_size, "train_size")
    valid_val = _validate_non_negative_int(val_size, "val_size")
    valid_test = _validate_non_negative_int(test_size, "test_size")
    if isinstance(dataset_seed, bool) or not isinstance(dataset_seed, int):
        raise ValueError(f"dataset_seed must be a strict int, got {dataset_seed!r}.")
    if not isinstance(generation_policy, str) or generation_policy not in GENERATION_POLICIES:
        raise ValueError(
            f"generation_policy must be one of {GENERATION_POLICIES}, got {generation_policy!r}."
        )

    valid_phases = validate_phase_ranges(phase_ranges)
    valid_bias = _validate_unit_interval(tactical_bias, "tactical_bias")
    valid_max_attempts = _validate_positive_int(max_attempts, "max_attempts")

    rng = _validate_rng(random.Random(dataset_seed))
    seen_keys: set[CanonicalKey] = set(excluded_canonical_keys) if excluded_canonical_keys else set()
    next_game_id = 0
    attempts = 0

    split_specs: dict[str, list[PositionSpec]] = {name: [] for name in SPLIT_NAMES}
    split_sizes = {
        "train": valid_train,
        "validation": valid_val,
        "test": valid_test,
    }

    for split_name in SPLIT_NAMES:
        target_count = split_sizes[split_name]
        phase_targets = _allocate_phase_targets(target_count)

        for idx, phase in enumerate(phase_targets):
            low, high = valid_phases[phase]
            # Çift/tek ply paritesi dönüşümlü seçilerek PLAYER_1 ve PLAYER_2 sırası dengelenir
            desired_parity = idx % 2

            created: PositionSpec | None = None
            while created is None:
                if attempts >= valid_max_attempts:
                    raise RuntimeError(
                        f"Exceeded max_attempts ({valid_max_attempts}) while generating "
                        f"{split_name} position #{idx + 1} (phase={phase})."
                    )
                attempts += 1
                game_id = next_game_id
                next_game_id += 1

                target_ply = _pick_target_ply(low, high, desired_parity, rng)
                game = ConnectFourGame(starting_player=PLAYER_1)
                moves: list[int] = []
                aborted_early = False

                # Karma politika; gerçekçi sığ Alpha-Beta, çeşitli açılışlı AB ve sezgisel strateji arasında döngüsel geçiş yapar
                sub_policy = game_id % 3 if generation_policy == "mixed" else 2

                for step in range(target_ply):
                    if game.is_terminal():
                        aborted_early = True
                        break
                    if sub_policy == 0:
                        col = _select_alphabeta_noisy_move(
                            game=game,
                            remaining_steps=target_ply - step,
                            step_idx=step,
                            diverse_opening=False,
                            rng=rng,
                        )
                    elif sub_policy == 1:
                        col = _select_alphabeta_noisy_move(
                            game=game,
                            remaining_steps=target_ply - step,
                            step_idx=step,
                            diverse_opening=True,
                            rng=rng,
                        )
                    else:
                        col = _select_simulation_move(
                            game=game,
                            remaining_steps=target_ply - step,
                            tactical_bias=valid_bias,
                            rng=rng,
                        )
                    game.make_move(col)
                    moves.append(col)

                if aborted_early or game.is_terminal():
                    continue

                key = canonical_board_key(game)
                if key in seen_keys:
                    continue

                seen_keys.add(key)
                has_win, has_block, has_gift = analyze_position_tactics(game)
                created = PositionSpec(
                    position_id=f"{split_name}_{idx:03d}_{phase}",
                    split=split_name,
                    phase=phase,
                    starting_player=PLAYER_1,
                    moves=tuple(moves),
                    source_game_id=game_id,
                    current_player=game.get_current_player(),
                    has_immediate_win=has_win,
                    has_immediate_block=has_block,
                    has_gift_trap=has_gift,
                )

            split_specs[split_name].append(created)

    return PositionDataset(
        dataset_seed=dataset_seed,
        train=tuple(split_specs["train"]),
        validation=tuple(split_specs["validation"]),
        test=tuple(split_specs["test"]),
        phase_ranges=valid_phases,
        tactical_bias=valid_bias,
    )


def save_dataset(dataset: PositionDataset, path: str | Path) -> Path:
    """Doğrulanmış bir PositionDataset nesnesini (hamle dizileri dahil) JSON'a kaydeder."""
    if not isinstance(dataset, PositionDataset):
        raise TypeError(f"dataset must be PositionDataset, got {type(dataset).__name__}.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dataset.to_dict(), indent=2), encoding="utf-8")
    return target


def load_dataset(path: str | Path) -> PositionDataset:
    """Bir PositionDataset nesnesini JSON'dan yükler ve yasallık ile sızıntısızlık değişmezlerini yeniden doğrular."""
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    return PositionDataset.from_dict(raw)
