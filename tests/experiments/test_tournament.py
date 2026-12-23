"""Adım 10 adil değişimli-rol turnuvası için birim testleri."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.experiments.tournament import (
    TOURNAMENT_GAME_FIELDNAMES,
    generate_tournament_openings,
    run_tournament_experiment,
)
from src.ga import canonical_board_key
from src.game import COLS


def test_generate_tournament_openings_are_legal_unique_and_cover_all_columns() -> None:
    openings = generate_tournament_openings(num_openings=14, openings_seed=9101, opening_plies=4)
    assert len(openings) == 14
    first_cols = [op.moves[0] for op in openings]
    assert set(first_cols) == set(range(COLS))

    keys = set()
    for op in openings:
        g = op.to_game()
        assert not g.is_terminal()
        assert g.get_move_count() == 4
        ck = canonical_board_key(g)
        assert ck not in keys
        keys.add(ck)


def test_tournament_swapped_pair_is_reproducible_and_refuses_overwrite(tmp_path: Path) -> None:
    # Önce handcrafted + random_ordering karşısında tek bir değişimli çift (1 açılış x 2 rol = 2 oyun) test edilir
    meta1 = run_tournament_experiment(
        output_dir=tmp_path,
        opponents=("handcrafted", "random_ordering"),
        num_openings=1,
        depth=2,
        openings_seed=9101,
        random_seeds=(7001,),
        run_id="pair_a",
        mode="smoke",
        verbose=False,
    )
    meta2 = run_tournament_experiment(
        output_dir=tmp_path,
        opponents=("handcrafted", "random_ordering"),
        num_openings=1,
        depth=2,
        openings_seed=9101,
        random_seeds=(7001,),
        run_id="pair_b",
        mode="smoke",
        verbose=False,
    )

    assert meta1["status"] == "COMPLETED"
    assert meta1["verification"]["actual_games"] == 4  # 1 açılış * 2 rol * 2 rakip
    assert meta1["verification"]["unique_keys_verified"] is True

    with (tmp_path / "pair_a" / "tournament_games.csv").open(encoding="utf-8") as f:
        rows1 = list(csv.DictReader(f))
    with (tmp_path / "pair_b" / "tournament_games.csv").open(encoding="utf-8") as f:
        rows2 = list(csv.DictReader(f))

    assert len(rows1) == 4
    assert tuple(rows1[0].keys()) == TOURNAMENT_GAME_FIELDNAMES

    # Birebir deterministik sonuçlar (winner, is_draw, ga_outcome, plies, expanded nodes)
    for r1, r2 in zip(rows1, rows2):
        for col in ("opening_id", "opponent", "ga_player", "winner", "is_draw", "ga_outcome", "ga_points", "total_plies", "ga_total_expanded", "opponent_total_expanded"):
            assert r1[col] == r2[col]

    # Her rakip için her iki değişimli rolün de yer aldığını kontrol et
    for opp in ("handcrafted", "random_ordering"):
        opp_rows = [r for r in rows1 if r["opponent"] == opp]
        assert {int(r["ga_player"]) for r in opp_rows} == {1, 2}

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_tournament_experiment(
            output_dir=tmp_path,
            opponents=("handcrafted",),
            num_openings=1,
            depth=2,
            run_id="pair_a",
            mode="smoke",
            verbose=False,
        )
