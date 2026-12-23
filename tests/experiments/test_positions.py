"""Bağımsız Aşama 9 kıyaslama ve geliştirme pozisyonu üretimi testleri."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.experiments.positions import (
    BenchmarkPositionSet,
    collect_excluded_canonical_keys,
    compute_file_sha256,
    generate_independent_position_set,
    load_position_set,
    save_position_set,
    validate_position_set,
)
from src.ga import canonical_board_key
from src.game import COLS, PLAYER_1, ConnectFourGame


def test_collect_excluded_canonical_keys_audits_prior_artifacts_without_writing() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    prior_bench = repo_root / "artifacts" / "member3_ga" / "benchmark_positions_60.json"
    existed_before = prior_bench.exists()

    # Önceki yapay olguların salt okunur denetimini yapar; eksikse prior benchmark bellekte yeniden üretilir
    audit = collect_excluded_canonical_keys(repo_root=repo_root, include_reconstructed_prior_benchmark=True)

    assert prior_bench.exists() is existed_before
    assert len(audit.excluded_keys) >= 228
    assert any("ga_dataset_candidate.json" in k for k in audit.source_counts)
    assert any("dataset_8d_60_30_45.json" in k for k in audit.source_counts)
    assert any("demo_default_weights_log.json" in k for k in audit.source_counts)
    if not existed_before:
        assert audit.reconstructed_prior_benchmark is True
        assert audit.reconstructed_prior_benchmark_seed is not None
        assert len(audit.excluded_keys) >= 280


def test_generate_validate_and_roundtrip_small_independent_set(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    audit = collect_excluded_canonical_keys(repo_root=repo_root, include_reconstructed_prior_benchmark=False)

    pos_set = generate_independent_position_set(
        name="unit_test_small",
        id_prefix="unit_pos",
        size=6,
        dataset_seed=31001,
        excluded_keys=audit.excluded_keys,
        exclusion_audit_meta=audit.to_metadata_dict(),
    )

    validate_position_set(
        pos_set,
        excluded_keys=audit.excluded_keys,
        expected_count=6,
        expected_phase_counts={"early": 2, "midgame": 2, "late": 2},
    )

    for pos in pos_set.positions:
        game = pos.to_game()
        assert not game.is_terminal()
        assert game.get_current_player() == pos.current_player
        assert game.get_move_count() == pos.move_count == len(pos.moves)

    out_file = tmp_path / "small_positions.json"
    saved_path, sha_hex = save_position_set(pos_set, out_file)
    assert saved_path == out_file
    assert len(sha_hex) == 64
    assert sha_hex == compute_file_sha256(out_file)

    reloaded = load_position_set(out_file)
    assert reloaded == pos_set


def test_validate_position_set_rejects_horizontal_mirror_leakage() -> None:
    game = ConnectFourGame(starting_player=PLAYER_1)
    moves = (0, 1, 2)
    for c in moves:
        game.make_move(c)
    mirrored_moves = tuple(COLS - 1 - c for c in moves)
    mirrored_game = ConnectFourGame(starting_player=PLAYER_1)
    for c in mirrored_moves:
        mirrored_game.make_move(c)

    # Ayna görüntü, aktif oyuncuyla birlikte birebir aynı kanonik anahtarı paylaşır
    assert canonical_board_key(game) == canonical_board_key(mirrored_game)

    audit_excluded = {canonical_board_key(mirrored_game)}
    pos_set = generate_independent_position_set(
        name="mirror_check",
        id_prefix="mchk",
        size=3,
        dataset_seed=31009,
        excluded_keys=audit_excluded,
    )
    validate_position_set(pos_set, excluded_keys=audit_excluded, expected_count=3)

    # Şimdi validate_position_set'in ayna çakışmasını yakaladığını açıkça doğrula
    first = pos_set.positions[0]
    first_mirror_moves = tuple(COLS - 1 - c for c in first.moves)
    mirror_game = ConnectFourGame(starting_player=first.starting_player)
    for c in first_mirror_moves:
        mirror_game.make_move(c)
    mirror_key = canonical_board_key(mirror_game)

    with pytest.raises(ValueError, match="Data leakage detected"):
        validate_position_set(pos_set, excluded_keys={mirror_key})


def test_validate_position_set_rejects_tampered_fingerprint() -> None:
    pos_set = generate_independent_position_set(
        name="tamper_check",
        id_prefix="tchk",
        size=3,
        dataset_seed=31015,
        excluded_keys=frozenset(),
    )
    tampered = BenchmarkPositionSet(
        name=pos_set.name,
        dataset_seed=pos_set.dataset_seed,
        generation_policy=pos_set.generation_policy,
        tactical_bias=pos_set.tactical_bias,
        phase_ranges=pos_set.phase_ranges,
        positions=pos_set.positions,
        phase_counts=pos_set.phase_counts,
        player_counts=pos_set.player_counts,
        tactical_counts=pos_set.tactical_counts,
        exclusion_audit=pos_set.exclusion_audit,
        content_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="content_sha256 mismatch"):
        validate_position_set(tampered)


def test_frozen_stage9_datasets_if_present_are_valid_and_disjoint() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    test_path = repo_root / "results" / "datasets" / "test_positions_60.json"
    dev_path = repo_root / "results" / "datasets" / "dev_positions_6.json"
    if not test_path.exists() or not dev_path.exists():
        pytest.skip("Frozen Stage 9 datasets have not been generated yet.")

    audit = collect_excluded_canonical_keys(repo_root=repo_root, include_reconstructed_prior_benchmark=True)
    test_set = load_position_set(test_path)
    dev_set = load_position_set(dev_path)

    validate_position_set(
        test_set,
        excluded_keys=audit.excluded_keys,
        expected_count=60,
        expected_phase_counts={"early": 20, "midgame": 20, "late": 20},
    )
    validate_position_set(
        dev_set,
        excluded_keys=audit.excluded_keys | test_set.canonical_keys(),
        expected_count=6,
        expected_phase_counts={"early": 2, "midgame": 2, "late": 2},
    )
    assert test_set.canonical_keys().isdisjoint(dev_set.canonical_keys())
