"""Bağımsız, veri sızıntısız Connect Four test ve geliştirme (dev) pozisyonu üretimi (Aşama 9).

Takım arkadaşlarının modüllerini veya çıktılarını değiştirmeden ``src.game`` ve
``src.ga`` genel API'lerini yeniden kullanır. Dışlanan kanonik anahtarlar yatay
yansımaya duyarsız ``(current_player, canonical_grid)`` demetleridir; böylece
önceki eğitim, doğrulama, test, demo veya kıyaslama tahtalarının yatay
yansımaları Aşama 9 değerlendirme kümesine sızamaz.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from src.ga import (
    DEFAULT_PHASE_RANGES,
    PHASE_NAMES,
    PositionDataset,
    PositionSpec,
    canonical_board_key,
    extract_canonical_keys_from_dataset,
    extract_canonical_keys_from_demo_log,
    generate_dataset,
    load_dataset,
)
from src.game import PLAYER_1, PLAYER_2, ConnectFourGame, GameEngineError

CanonicalKey = tuple[int, tuple[tuple[int, ...], ...]]

DEFAULT_TEST_SEED: Final[int] = 20260
DEFAULT_DEV_SEED: Final[int] = 30300
DEFAULT_TEST_SIZE: Final[int] = 60
DEFAULT_DEV_SIZE: Final[int] = 6
DEFAULT_TACTICAL_BIAS: Final[float] = 0.5
DEFAULT_GENERATION_POLICY: Final[str] = "mixed"
DEFAULT_MAX_ATTEMPTS: Final[int] = 20000

# Diskte artifacts/member3_ga/benchmark_positions_60.json bulunmadığında bellekte
# yeniden oluşturmak için scripts/member3_ga/run_comprehensive_benchmark.py belgesindeki tarif.
_PRIOR_BENCHMARK_SEED_START: Final[int] = 5000
_PRIOR_BENCHMARK_SEED_END: Final[int] = 5100
_PRIOR_BENCHMARK_SIZE: Final[int] = 60


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _canonical_key_sha256(key: CanonicalKey) -> str:
    payload = json.dumps({"player": key[0], "grid": [list(row) for row in key[1]]}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_file_sha256(path: str | Path) -> str:
    """Diskteki bir dosyanın küçük harfli SHA-256 onaltılık (hex) özetini döndürür."""
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def _compute_positions_content_sha256(
    *,
    name: str,
    dataset_seed: int,
    generation_policy: str,
    tactical_bias: float,
    positions: Sequence[BenchmarkPosition],
) -> str:
    payload = {
        "name": name,
        "dataset_seed": dataset_seed,
        "generation_policy": generation_policy,
        "tactical_bias": tactical_bias,
        "positions": [
            {
                "position_id": p.position_id,
                "phase": p.phase,
                "starting_player": p.starting_player,
                "current_player": p.current_player,
                "moves": list(p.moves),
                "canonical_hash": p.canonical_hash,
            }
            for p in positions
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ExclusionAudit:
    """Veri sızıntısını önlemek için dışlanan önceki kanonik tahta anahtarlarının özeti."""

    excluded_keys: frozenset[CanonicalKey]
    source_counts: dict[str, int]
    missing_files: tuple[str, ...]
    reconstructed_prior_benchmark: bool
    reconstructed_prior_benchmark_seed: int | None
    verification_limits: tuple[str, ...]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "total_excluded_canonical_keys": len(self.excluded_keys),
            "source_counts": dict(self.source_counts),
            "missing_files": list(self.missing_files),
            "reconstructed_prior_benchmark": self.reconstructed_prior_benchmark,
            "reconstructed_prior_benchmark_seed": self.reconstructed_prior_benchmark_seed,
            "verification_limits": list(self.verification_limits),
        }


def _reconstruct_prior_benchmark_in_memory(
    base_excluded: AbstractSet[CanonicalKey],
) -> tuple[set[CanonicalKey], int | None]:
    """Önceki 60 pozisyonluk kıyaslama anahtarlarını artifacts/member3_ga içine yazmadan bellekte yeniden üretir."""
    for seed in range(_PRIOR_BENCHMARK_SEED_START, _PRIOR_BENCHMARK_SEED_END):
        try:
            ds = generate_dataset(
                train_size=0,
                val_size=0,
                test_size=_PRIOR_BENCHMARK_SIZE,
                dataset_seed=seed,
                tactical_bias=0.5,
                max_attempts=DEFAULT_MAX_ATTEMPTS,
                generation_policy="mixed",
                excluded_canonical_keys=base_excluded,
            )
        except RuntimeError:
            continue
        # Aşama 8 kıyaslama kümesinin belgelendirilmiş taktik eşik koşulunu sağlayan ilk tohumu seçer.
        tc = ds.summarize().test.tactical_counts
        if tc["immediate_win"] >= 4 and tc["immediate_block"] >= 6 and tc["gift_trap"] >= 6:
            return extract_canonical_keys_from_dataset(ds), seed
    return set(), None


def collect_excluded_canonical_keys(
    repo_root: str | Path | None = None,
    *,
    include_reconstructed_prior_benchmark: bool = True,
) -> ExclusionAudit:
    """Mevcut tüm önceki veri kümelerinden ve demo günlüklerinden ayna-değişmez kanonik anahtarları toplar."""
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    artifacts_dir = root / "artifacts" / "member3_ga"

    excluded: set[CanonicalKey] = set()
    source_counts: dict[str, int] = {}
    missing_files: list[str] = []
    limits: list[str] = [
        "Canonical deduplication checks exact boards and horizontal mirrors with active player, "
        "covering all committed prior datasets/demo logs in artifacts/member3_ga.",
        "Any uncommitted or external positions not stored in the repository cannot be audited for overlap.",
    ]

    prior_dataset_files = (
        artifacts_dir / "ga_dataset_candidate.json",
        artifacts_dir / "dataset_8d_60_30_45.json",
    )
    for path in prior_dataset_files:
        rel = path.relative_to(root).as_posix()
        if path.exists():
            ds = load_dataset(path)
            keys = extract_canonical_keys_from_dataset(ds)
            source_counts[rel] = len(keys)
            excluded |= keys
        else:
            missing_files.append(rel)

    demo_dir = artifacts_dir / "demo_logs"
    if demo_dir.exists() and demo_dir.is_dir():
        demo_files = sorted(demo_dir.glob("*.json"))
        if not demo_files:
            missing_files.append(demo_dir.relative_to(root).as_posix())
        for demo_path in demo_files:
            rel = demo_path.relative_to(root).as_posix()
            keys = extract_canonical_keys_from_demo_log(demo_path)
            source_counts[rel] = len(keys)
            excluded |= keys
    else:
        missing_files.append(demo_dir.relative_to(root).as_posix())

    prior_benchmark_path = artifacts_dir / "benchmark_positions_60.json"
    prior_benchmark_rel = prior_benchmark_path.relative_to(root).as_posix()
    reconstructed = False
    reconstructed_seed: int | None = None

    if prior_benchmark_path.exists():
        ds_bench = load_dataset(prior_benchmark_path)
        bench_keys = extract_canonical_keys_from_dataset(ds_bench)
        source_counts[prior_benchmark_rel] = len(bench_keys)
        excluded |= bench_keys
    else:
        missing_files.append(prior_benchmark_rel)
        if include_reconstructed_prior_benchmark:
            bench_keys, reconstructed_seed = _reconstruct_prior_benchmark_in_memory(excluded)
            if bench_keys and reconstructed_seed is not None:
                reconstructed = True
                source_counts[f"{prior_benchmark_rel} (reconstructed in-memory, seed={reconstructed_seed})"] = len(
                    bench_keys
                )
                excluded |= bench_keys
                limits.append(
                    f"{prior_benchmark_rel} was absent on disk; its {len(bench_keys)} canonical keys were "
                    f"reconstructed in memory using the documented Stage 8 recipe (seed={reconstructed_seed}) "
                    "without writing into artifacts/member3_ga."
                )
            else:
                limits.append(
                    f"{prior_benchmark_rel} was absent on disk and could not be reconstructed in memory."
                )
        else:
            limits.append(
                f"{prior_benchmark_rel} was absent on disk and in-memory reconstruction was disabled."
            )

    return ExclusionAudit(
        excluded_keys=frozenset(excluded),
        source_counts=source_counts,
        missing_files=tuple(missing_files),
        reconstructed_prior_benchmark=reconstructed,
        reconstructed_prior_benchmark_seed=reconstructed_seed,
        verification_limits=tuple(limits),
    )


def _replay_and_validate_position(starting_player: int, moves: Sequence[int]) -> ConnectFourGame:
    """Boş bir tahtadan başlayarak her hamleyi yeniden oynatır; hamle geçerliliğini ve oyun sonu olmadığını doğrular."""
    if isinstance(starting_player, bool) or starting_player not in (PLAYER_1, PLAYER_2):
        raise ValueError(f"Invalid starting_player: {starting_player!r}.")
    game = ConnectFourGame(starting_player=starting_player)
    for idx, col in enumerate(moves):
        if isinstance(col, bool) or not isinstance(col, int):
            raise ValueError(f"moves[{idx}] must be an integer column, got {col!r}.")
        if game.is_terminal():
            raise ValueError(f"Position reached terminal state prematurely before move index {idx}.")
        try:
            game.make_move(col)
        except GameEngineError as exc:
            raise ValueError(f"Illegal move at index {idx} (col={col}): {exc}") from exc
    if game.is_terminal():
        raise ValueError("Replayed position ended in a terminal state (win or draw).")
    return game


@dataclass(frozen=True)
class BenchmarkPosition:
    """Değişmez, doğrulanmış ve oyun sonu olmayan tek bir Connect Four kıyaslama pozisyonu."""

    position_id: str
    phase: str
    starting_player: int
    current_player: int
    moves: tuple[int, ...]
    move_count: int
    canonical_hash: str
    has_immediate_win: bool
    has_immediate_block: bool
    has_gift_trap: bool

    def to_game(self) -> ConnectFourGame:
        """Saklanan hamle dizisini yeniden oynatarak temiz bir ConnectFourGame örneği oluşturur."""
        return _replay_and_validate_position(self.starting_player, self.moves)

    def canonical_key(self) -> CanonicalKey:
        """Aktif oyuncu dahil ayna-değişmez kanonik tahta anahtarını hesaplar."""
        return canonical_board_key(self.to_game())

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_id": self.position_id,
            "phase": self.phase,
            "starting_player": self.starting_player,
            "current_player": self.current_player,
            "moves": list(self.moves),
            "move_count": self.move_count,
            "canonical_hash": self.canonical_hash,
            "has_immediate_win": self.has_immediate_win,
            "has_immediate_block": self.has_immediate_block,
            "has_gift_trap": self.has_gift_trap,
        }

    @classmethod
    def from_position_spec(cls, spec: PositionSpec, *, id_prefix: str, index: int) -> BenchmarkPosition:
        game = _replay_and_validate_position(spec.starting_player, spec.moves)
        if game.get_current_player() != spec.current_player:
            raise ValueError(
                f"current_player mismatch for {spec.position_id}: expected {spec.current_player}, "
                f"replayed {game.get_current_player()}."
            )
        ckey = canonical_board_key(game)
        return cls(
            position_id=f"{id_prefix}_{index:03d}_{spec.phase}",
            phase=spec.phase,
            starting_player=spec.starting_player,
            current_player=spec.current_player,
            moves=tuple(spec.moves),
            move_count=len(spec.moves),
            canonical_hash=_canonical_key_sha256(ckey),
            has_immediate_win=spec.has_immediate_win,
            has_immediate_block=spec.has_immediate_block,
            has_gift_trap=spec.has_gift_trap,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchmarkPosition:
        required = {
            "position_id",
            "phase",
            "starting_player",
            "current_player",
            "moves",
            "move_count",
            "canonical_hash",
            "has_immediate_win",
            "has_immediate_block",
            "has_gift_trap",
        }
        missing = required - set(data.keys())
        if missing:
            raise ValueError(f"BenchmarkPosition missing fields: {sorted(missing)}.")
        moves = tuple(data["moves"])
        return cls(
            position_id=str(data["position_id"]),
            phase=str(data["phase"]),
            starting_player=int(data["starting_player"]),
            current_player=int(data["current_player"]),
            moves=moves,
            move_count=int(data["move_count"]),
            canonical_hash=str(data["canonical_hash"]),
            has_immediate_win=bool(data["has_immediate_win"]),
            has_immediate_block=bool(data["has_immediate_block"]),
            has_gift_trap=bool(data["has_gift_trap"]),
        )


@dataclass(frozen=True)
class BenchmarkPositionSet:
    """Aşama 9 değerlendirmesi için dondurulmuş, kendi kendini doğrulayan Connect Four pozisyon kümesi."""

    name: str
    dataset_seed: int
    generation_policy: str
    tactical_bias: float
    phase_ranges: dict[str, tuple[int, int]]
    positions: tuple[BenchmarkPosition, ...]
    phase_counts: dict[str, int]
    player_counts: dict[str, int]
    tactical_counts: dict[str, int]
    exclusion_audit: dict[str, Any]
    content_sha256: str

    def canonical_keys(self) -> set[CanonicalKey]:
        return {pos.canonical_key() for pos in self.positions}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dataset_seed": self.dataset_seed,
            "generation_policy": self.generation_policy,
            "tactical_bias": self.tactical_bias,
            "phase_ranges": {k: list(v) for k, v in self.phase_ranges.items()},
            "total_positions": len(self.positions),
            "phase_counts": dict(self.phase_counts),
            "player_counts": dict(self.player_counts),
            "tactical_counts": dict(self.tactical_counts),
            "exclusion_audit": dict(self.exclusion_audit),
            "content_sha256": self.content_sha256,
            "positions": [pos.to_dict() for pos in self.positions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchmarkPositionSet:
        required = {
            "name",
            "dataset_seed",
            "generation_policy",
            "tactical_bias",
            "phase_ranges",
            "phase_counts",
            "player_counts",
            "tactical_counts",
            "exclusion_audit",
            "content_sha256",
            "positions",
        }
        missing = required - set(data.keys())
        if missing:
            raise ValueError(f"BenchmarkPositionSet missing fields: {sorted(missing)}.")
        phase_ranges = {str(k): (int(v[0]), int(v[1])) for k, v in data["phase_ranges"].items()}
        positions = tuple(BenchmarkPosition.from_dict(item) for item in data["positions"])
        pos_set = cls(
            name=str(data["name"]),
            dataset_seed=int(data["dataset_seed"]),
            generation_policy=str(data["generation_policy"]),
            tactical_bias=float(data["tactical_bias"]),
            phase_ranges=phase_ranges,
            positions=positions,
            phase_counts={str(k): int(v) for k, v in data["phase_counts"].items()},
            player_counts={str(k): int(v) for k, v in data["player_counts"].items()},
            tactical_counts={str(k): int(v) for k, v in data["tactical_counts"].items()},
            exclusion_audit=dict(data["exclusion_audit"]),
            content_sha256=str(data["content_sha256"]),
        )
        validate_position_set(pos_set)
        return pos_set


def validate_position_set(
    position_set: BenchmarkPositionSet,
    *,
    excluded_keys: AbstractSet[CanonicalKey] | None = None,
    expected_count: int | None = None,
    expected_phase_counts: Mapping[str, int] | None = None,
) -> None:
    """Geçerlilik, oyun sonu olmama, benzersizlik, ayna-ayrıklık, dağılım ve parmak izini doğrular."""
    if expected_count is not None and len(position_set.positions) != expected_count:
        raise ValueError(
            f"Expected {expected_count} positions in {position_set.name!r}, got {len(position_set.positions)}."
        )

    seen_ids: set[str] = set()
    seen_keys: set[CanonicalKey] = set()
    actual_phases = {phase: 0 for phase in PHASE_NAMES}
    actual_players = {str(PLAYER_1): 0, str(PLAYER_2): 0}

    for pos in position_set.positions:
        if pos.position_id in seen_ids:
            raise ValueError(f"Duplicate position_id detected: {pos.position_id!r}.")
        seen_ids.add(pos.position_id)

        if pos.phase not in PHASE_NAMES:
            raise ValueError(f"Unknown phase {pos.phase!r} in {pos.position_id!r}.")
        if pos.move_count != len(pos.moves):
            raise ValueError(
                f"move_count ({pos.move_count}) != len(moves) ({len(pos.moves)}) for {pos.position_id!r}."
            )

        game = _replay_and_validate_position(pos.starting_player, pos.moves)
        if game.get_current_player() != pos.current_player:
            raise ValueError(
                f"current_player mismatch for {pos.position_id!r}: declared {pos.current_player}, "
                f"replayed {game.get_current_player()}."
            )

        # Yatay ayna simetrilerini tekilleştirerek küme içi tekrar ve dışlanan anahtar sızıntısını denetler.
        ckey = canonical_board_key(game)
        actual_hash = _canonical_key_sha256(ckey)
        if actual_hash != pos.canonical_hash:
            raise ValueError(f"canonical_hash mismatch for {pos.position_id!r}.")

        if ckey in seen_keys:
            raise ValueError(f"Duplicate or horizontally mirrored position detected: {pos.position_id!r}.")
        seen_keys.add(ckey)

        if excluded_keys is not None and ckey in excluded_keys:
            raise ValueError(
                f"Data leakage detected: {pos.position_id!r} (or its mirror) overlaps with excluded keys."
            )

        actual_phases[pos.phase] += 1
        actual_players[str(pos.current_player)] += 1

    if actual_phases != position_set.phase_counts:
        raise ValueError(
            f"Declared phase_counts {position_set.phase_counts} != actual {actual_phases}."
        )
    if actual_players != position_set.player_counts:
        raise ValueError(
            f"Declared player_counts {position_set.player_counts} != actual {actual_players}."
        )
    if expected_phase_counts is not None and actual_phases != dict(expected_phase_counts):
        raise ValueError(
            f"Expected phase distribution {dict(expected_phase_counts)}, got {actual_phases}."
        )

    expected_sha = _compute_positions_content_sha256(
        name=position_set.name,
        dataset_seed=position_set.dataset_seed,
        generation_policy=position_set.generation_policy,
        tactical_bias=position_set.tactical_bias,
        positions=position_set.positions,
    )
    if position_set.content_sha256 != expected_sha:
        raise ValueError(
            f"content_sha256 mismatch for {position_set.name!r}: stored {position_set.content_sha256}, "
            f"computed {expected_sha}."
        )


def generate_independent_position_set(
    *,
    name: str,
    id_prefix: str,
    size: int,
    dataset_seed: int,
    excluded_keys: AbstractSet[CanonicalKey],
    exclusion_audit_meta: Mapping[str, Any] | None = None,
    generation_policy: str = DEFAULT_GENERATION_POLICY,
    tactical_bias: float = DEFAULT_TACTICAL_BIAS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    max_seed_fallback: int = 100,
) -> BenchmarkPositionSet:
    """src.ga.generate_dataset kullanarak yeni ve bağımsız bir Connect Four pozisyon kümesi üretir.

    Pozisyonlar ASLA GA veya arama performansına göre seçilmez; ``dataset_seed``
    değerinden başlayarak ``size`` adet sızıntısız pozisyon üretmeyi başaran ilk
    tohum deterministik olarak kullanılır.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError(f"size must be a positive int, got {size!r}.")
    if isinstance(dataset_seed, bool) or not isinstance(dataset_seed, int):
        raise ValueError(f"dataset_seed must be a strict int, got {dataset_seed!r}.")

    chosen_ds: PositionDataset | None = None
    actual_seed: int | None = None
    for offset in range(max_seed_fallback):
        candidate_seed = dataset_seed + offset
        try:
            chosen_ds = generate_dataset(
                train_size=0,
                val_size=0,
                test_size=size,
                dataset_seed=candidate_seed,
                phase_ranges=DEFAULT_PHASE_RANGES,
                tactical_bias=tactical_bias,
                max_attempts=max_attempts,
                generation_policy=generation_policy,
                excluded_canonical_keys=excluded_keys,
            )
            actual_seed = candidate_seed
            break
        except RuntimeError:
            continue

    if chosen_ds is None or actual_seed is None:
        raise RuntimeError(
            f"Could not generate {size} leakage-free positions starting from seed={dataset_seed}."
        )

    positions = tuple(
        BenchmarkPosition.from_position_spec(spec, id_prefix=id_prefix, index=idx)
        for idx, spec in enumerate(chosen_ds.test)
    )
    summary = chosen_ds.summarize().test
    phase_counts = dict(summary.phase_counts)
    player_counts = {str(k): v for k, v in summary.player_counts.items()}
    tactical_counts = dict(summary.tactical_counts)

    content_sha = _compute_positions_content_sha256(
        name=name,
        dataset_seed=actual_seed,
        generation_policy=generation_policy,
        tactical_bias=tactical_bias,
        positions=positions,
    )

    pos_set = BenchmarkPositionSet(
        name=name,
        dataset_seed=actual_seed,
        generation_policy=generation_policy,
        tactical_bias=tactical_bias,
        phase_ranges=dict(chosen_ds.phase_ranges),
        positions=positions,
        phase_counts=phase_counts,
        player_counts=player_counts,
        tactical_counts=tactical_counts,
        exclusion_audit=dict(exclusion_audit_meta) if exclusion_audit_meta is not None else {},
        content_sha256=content_sha,
    )
    validate_position_set(pos_set, excluded_keys=excluded_keys, expected_count=size)
    return pos_set


def save_position_set(position_set: BenchmarkPositionSet, path: str | Path) -> tuple[Path, str]:
    """Bir BenchmarkPositionSet nesnesini doğrulayıp JSON olarak kaydeder ve ``(path, file_sha256)`` döndürür."""
    validate_position_set(position_set)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(position_set.to_dict(), indent=2) + "\n", encoding="utf-8")
    return target, compute_file_sha256(target)


def load_position_set(path: str | Path) -> BenchmarkPositionSet:
    """JSON dosyasından bir BenchmarkPositionSet yükler ve tüm değişmezleri yeniden doğrular."""
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("Position set JSON root must be an object.")
    return BenchmarkPositionSet.from_dict(raw)


def build_and_freeze_datasets(
    output_dir: str | Path,
    *,
    repo_root: str | Path | None = None,
    test_size: int = DEFAULT_TEST_SIZE,
    test_seed: int = DEFAULT_TEST_SEED,
    dev_size: int = DEFAULT_DEV_SIZE,
    dev_seed: int = DEFAULT_DEV_SEED,
    force: bool = False,
) -> dict[str, Any]:
    """Bağımsız test kümesini ve ayrı küçük geliştirme (dev) kümesini output_dir altında üretip dondurur."""
    out_path = Path(output_dir)
    test_file = out_path / f"test_positions_{test_size}.json"
    dev_file = out_path / f"dev_positions_{dev_size}.json"

    if not force and (test_file.exists() or dev_file.exists()):
        raise FileExistsError(
            f"Refusing to overwrite existing frozen dataset(s) in {out_path}. Pass --force explicitly."
        )

    audit = collect_excluded_canonical_keys(repo_root=repo_root, include_reconstructed_prior_benchmark=True)
    audit_meta = audit.to_metadata_dict()

    test_set = generate_independent_position_set(
        name=f"stage9_test_{test_size}",
        id_prefix="eval_test",
        size=test_size,
        dataset_seed=test_seed,
        excluded_keys=audit.excluded_keys,
        exclusion_audit_meta=audit_meta,
    )
    # Geliştirme (dev) kümesinin yeni üretilen test kümesiyle (ve aynalarıyla) çakışmasını engeller.
    test_keys = test_set.canonical_keys()
    dev_excluded = set(audit.excluded_keys) | test_keys
    dev_audit_meta = {
        **audit_meta,
        "also_excluded_stage9_test_keys": len(test_keys),
        "total_excluded_canonical_keys": len(dev_excluded),
    }

    dev_set = generate_independent_position_set(
        name=f"stage9_dev_{dev_size}",
        id_prefix="eval_dev",
        size=dev_size,
        dataset_seed=dev_seed,
        excluded_keys=dev_excluded,
        exclusion_audit_meta=dev_audit_meta,
    )

    _, test_file_sha = save_position_set(test_set, test_file)
    _, dev_file_sha = save_position_set(dev_set, dev_file)

    manifest = {
        "test_dataset": {
            "path": test_file.as_posix(),
            "name": test_set.name,
            "dataset_seed": test_set.dataset_seed,
            "total_positions": len(test_set.positions),
            "phase_counts": test_set.phase_counts,
            "player_counts": test_set.player_counts,
            "tactical_counts": test_set.tactical_counts,
            "content_sha256": test_set.content_sha256,
            "file_sha256": test_file_sha,
        },
        "dev_dataset": {
            "path": dev_file.as_posix(),
            "name": dev_set.name,
            "dataset_seed": dev_set.dataset_seed,
            "total_positions": len(dev_set.positions),
            "phase_counts": dev_set.phase_counts,
            "player_counts": dev_set.player_counts,
            "tactical_counts": dev_set.tactical_counts,
            "content_sha256": dev_set.content_sha256,
            "file_sha256": dev_file_sha,
        },
        "exclusion_audit": audit_meta,
    }
    manifest_file = out_path / "datasets_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and freeze independent Stage 9 Connect Four test and dev datasets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results") / "datasets",
        help="Output directory for frozen position sets (default: results/datasets).",
    )
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--test-seed", type=int, default=DEFAULT_TEST_SEED)
    parser.add_argument("--dev-size", type=int, default=DEFAULT_DEV_SIZE)
    parser.add_argument("--dev-seed", type=int, default=DEFAULT_DEV_SEED)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing frozen dataset files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Aşama 9 test ve geliştirme (dev) veri kümelerini üretip dondurmak için CLI giriş noktası."""
    args = _build_arg_parser().parse_args(argv)
    manifest = build_and_freeze_datasets(
        output_dir=args.output_dir,
        test_size=args.test_size,
        test_seed=args.test_seed,
        dev_size=args.dev_size,
        dev_seed=args.dev_seed,
        force=args.force,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
