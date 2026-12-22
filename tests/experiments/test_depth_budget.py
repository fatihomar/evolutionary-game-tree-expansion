"""Unit tests for Step 9 cumulative time-budget achievable depth experiment."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.experiments.depth_budget import (
    DEPTH_BUDGET_FIELDNAMES,
    measure_achievable_depth_single,
    run_achievable_depth_experiment,
)
from src.experiments.positions import load_position_set
from src.game import COLS, ROWS, ConnectFourGame


def test_tiny_budget_records_depth_zero_and_positive_overshoot() -> None:
    game = ConnectFourGame()
    board_before = game.get_board_copy()

    # Impossibly tiny budget (0.0001 ms) guarantees depth 1 exceeds budget -> achieved_depth == 0
    row = measure_achievable_depth_single(
        game,
        algorithm="minimax",
        run_id="tiny_budget",
        position_id="empty",
        phase="early",
        budget_ms=0.0001,
        depth_cap=8,
    )
    assert game.get_board_copy() == board_before
    assert row.achieved_depth == 0
    assert row.attempted_depth == 1
    assert row.time_at_achieved_ms == 0.0
    assert row.total_cumulative_ms > row.budget_ms
    assert row.overshoot_ms == pytest.approx(row.total_cumulative_ms - row.budget_ms)
    assert row.stopped_by_budget is True
    assert row.reached_depth_3_plus is False


def test_depth_cap_respects_remaining_cells_and_never_exceeds_cap() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dev_set = load_position_set(repo_root / "results" / "datasets" / "dev_positions_6.json")
    pos = dev_set.positions[2]  # late position
    game = pos.to_game()

    # Generous budget with small cap=2 -> stops cleanly at depth 2 with zero overshoot
    row = measure_achievable_depth_single(
        game,
        algorithm="ga_frozen",
        run_id="cap_check",
        position_id=pos.position_id,
        phase=pos.phase,
        budget_ms=5000.0,
        depth_cap=2,
    )
    expected_cap = min(2, ROWS * COLS - game.get_move_count())
    assert row.max_possible_depth == expected_cap
    assert row.achieved_depth == expected_cap
    assert row.overshoot_ms == 0.0
    assert row.stopped_by_budget is False
    assert row.reached_cap is True


def test_depth_budget_experiment_writes_valid_csv_and_refuses_overwrite(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dev_dataset = repo_root / "results" / "datasets" / "dev_positions_6.json"

    meta = run_achievable_depth_experiment(
        dataset_path=dev_dataset,
        output_dir=tmp_path,
        budget_ms=10.0,
        depth_cap=4,
        random_seeds=(7001, 7002),
        repeats=2,
        run_id="db_smoke",
        mode="smoke",
        max_positions=2,
    )
    # 2 positions * 7 runners * 2 repeats = 28 rows
    assert meta["status"] == "COMPLETED"
    assert meta["verification"]["actual_raw_rows"] == 28
    assert meta["verification"]["unique_keys_verified"] is True

    raw_path = tmp_path / "db_smoke" / "achievable_depth_raw.csv"
    with raw_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 28
    assert tuple(rows[0].keys()) == DEPTH_BUDGET_FIELDNAMES

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_achievable_depth_experiment(
            dataset_path=dev_dataset,
            output_dir=tmp_path,
            budget_ms=10.0,
            depth_cap=4,
            random_seeds=(7001,),
            repeats=1,
            run_id="db_smoke",
            mode="smoke",
            max_positions=1,
        )
