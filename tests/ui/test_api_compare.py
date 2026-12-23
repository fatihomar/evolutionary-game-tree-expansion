"""Tests for Stage 10 Step 4 live 6-algorithm comparison endpoint (/api/compare)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.experiments.runner import ALGORITHMS
from src.ui.app import create_app

EXAMPLE_MOVES = [3, 3, 2, 2, 3, 4, 4, 1]


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_compare_example_position_verifies_all_six_methods(
    client: TestClient, depth: int
) -> None:
    res = client.post("/api/compare", json={"moves": EXAMPLE_MOVES, "depth": depth})
    assert res.status_code == 200
    data = res.json()

    assert data["measurement_scope"] == "live_single_position"
    assert data["depth"] == depth
    assert data["state"]["moves"] == EXAMPLE_MOVES
    assert data["state"]["next_player"] == 1
    assert data["all_scores_match_minimax"] is True
    assert data["all_moves_optimal"] is True

    results = data["results"]
    assert [r["algorithm"] for r in results] == list(ALGORITHMS)

    minimax_row = results[0]
    assert minimax_row["best_score"] == data["minimax_score"]
    assert minimax_row["node_reduction_vs_minimax_pct"] == 0.0

    for entry in results:
        assert entry["score_matches_minimax"] is True
        assert entry["move_is_legal"] is True
        assert entry["move_is_optimal"] is True
        assert entry["expanded_nodes"] == entry["visited_nodes"] - entry["evaluated_nodes"]
        assert entry["elapsed_ms"] >= 0.0

    min_expanded = min(r["expanded_nodes"] for r in results)
    expected_best_expanded = [
        r["algorithm"] for r in results if r["expanded_nodes"] == min_expanded
    ]
    assert data["best_expanded_algorithms"] == expected_best_expanded

    min_time = min(r["elapsed_ms"] for r in results)
    expected_best_time = [
        r["algorithm"] for r in results if r["elapsed_ms"] == min_time
    ]
    assert data["best_time_algorithms"] == expected_best_time


def test_compare_rejects_terminal_board(client: TestClient) -> None:
    win_moves = [0, 0, 1, 1, 2, 2, 3]
    res = client.post("/api/compare", json={"moves": win_moves, "depth": 3})
    assert res.status_code == 400


@pytest.mark.parametrize("bad_depth", [0, 5, -1, True])
def test_compare_rejects_invalid_depth(client: TestClient, bad_depth: object) -> None:
    res = client.post("/api/compare", json={"moves": EXAMPLE_MOVES, "depth": bad_depth})
    assert res.status_code in (400, 422)
