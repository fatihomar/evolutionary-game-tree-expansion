"""Tests for Stage 10 Step 2 FastAPI core endpoints (/api/health, /api/state, /api/ai-move)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.experiments.runner import ALGORITHMS
from src.ui.app import create_app

EXAMPLE_MOVES = [3, 3, 2, 2, 3, 4, 4, 1]

# Verified 42-move draw sequence (no 4-in-a-row)
DRAW_MOVES = [
    0, 1, 0, 1, 0, 1,
    1, 0, 1, 0, 1, 0,
    2, 3, 2, 3, 2, 3,
    3, 2, 3, 2, 3, 2,
    4, 5, 4, 5, 4, 5,
    5, 4, 5, 4, 5, 4,
    6, 6, 6, 6, 6, 6,
]


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["frozen_ga_loaded"] is True
    assert data["max_depth"] == 4
    assert data["algorithms"] == list(ALGORITHMS)


def test_unknown_api_route_returns_json_404(client: TestClient) -> None:
    res = client.get("/api/does-not-exist")
    assert res.status_code == 404
    assert res.headers["content-type"].startswith("application/json")
    assert "detail" in res.json()


def test_example_position_matches_reference(client: TestClient) -> None:
    res = client.post("/api/state", json={"moves": EXAMPLE_MOVES})
    assert res.status_code == 200
    data = res.json()
    assert data["move_count"] == 8
    assert data["next_player"] == 1
    assert data["winner"] is None
    assert data["is_terminal"] is False
    assert data["is_draw"] is False
    assert data["last_move"] == {"row": 5, "col": 1}
    assert data["winning_cells"] == []

    board = data["board"]
    red_count = sum(cell == 1 for row in board for cell in row)
    yellow_count = sum(cell == 2 for row in board for cell in row)
    assert red_count == 4
    assert yellow_count == 4
    assert board[3][3] == 1
    assert board[4][2] == 2
    assert board[4][3] == 2
    assert board[4][4] == 1
    assert board[5][1] == 2
    assert board[5][2] == 1
    assert board[5][3] == 1
    assert board[5][4] == 2


def test_win_state_derives_winning_cells_and_clears_next_player(client: TestClient) -> None:
    # Red plays col 0..3 on bottom row, Yellow plays col 0..2 on row 4 -> Red wins horizontally
    win_moves = [0, 0, 1, 1, 2, 2, 3]
    res = client.post("/api/state", json={"moves": win_moves})
    assert res.status_code == 200
    data = res.json()
    assert data["is_terminal"] is True
    assert data["is_draw"] is False
    assert data["winner"] == 1
    assert data["status"] == "WIN_PLAYER_1"
    assert data["next_player"] is None
    assert data["legal_moves"] == []
    assert data["winning_cells"] == [
        {"row": 5, "col": 0},
        {"row": 5, "col": 1},
        {"row": 5, "col": 2},
        {"row": 5, "col": 3},
    ]


def test_draw_state_detected_cleanly(client: TestClient) -> None:
    res = client.post("/api/state", json={"moves": DRAW_MOVES})
    assert res.status_code == 200
    data = res.json()
    assert data["move_count"] == 42
    assert data["is_terminal"] is True
    assert data["is_draw"] is True
    assert data["winner"] is None
    assert data["next_player"] is None
    assert data["winning_cells"] == []
    assert data["legal_moves"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"moves": [True]},
        {"moves": [3.0]},
        {"moves": ["3"]},
        {"moves": [-1]},
        {"moves": [7]},
        {"moves": [0] * 7},          # column full
        {"moves": [0, 0, 1, 1, 2, 2, 3, 4]},  # move after win
        {"moves": [0] * 43},         # exceeds 42
    ],
)
def test_state_rejects_invalid_inputs(client: TestClient, payload: dict) -> None:
    res = client.post("/api/state", json=payload)
    assert res.status_code in (400, 422)


@pytest.mark.parametrize(
    "payload",
    [
        {"moves": [], "algorithm": "ga_frozen", "depth": 0},
        {"moves": [], "algorithm": "ga_frozen", "depth": 5},
        {"moves": [], "algorithm": "ga_frozen", "depth": True},
        {"moves": [], "algorithm": "unknown_algo", "depth": 2},
        {"moves": [0, 0, 1, 1, 2, 2, 3], "algorithm": "ga_frozen", "depth": 2},  # terminal
    ],
)
def test_ai_move_rejects_invalid_inputs(client: TestClient, payload: dict) -> None:
    res = client.post("/api/ai-move", json=payload)
    assert res.status_code in (400, 422)


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_ai_move_all_six_algorithms(client: TestClient, algorithm: str) -> None:
    res = client.post(
        "/api/ai-move",
        json={"moves": EXAMPLE_MOVES, "algorithm": algorithm, "depth": 2},
    )
    assert res.status_code == 200
    data = res.json()
    state = data["state"]
    ai = data["ai_move"]

    assert state["move_count"] == 9
    assert ai["algorithm"] == algorithm
    assert ai["depth"] == 2
    assert 0 <= ai["column"] <= 6
    assert state["moves"][-1] == ai["column"]
    assert ai["visited_nodes"] >= ai["evaluated_nodes"]
    assert ai["expanded_nodes"] == ai["visited_nodes"] - ai["evaluated_nodes"]
    assert ai["elapsed_ms"] >= 0.0

    if algorithm == "random_ordering":
        assert ai["ordering_seed"] == 7001
        assert ai["training_seed"] is None
    elif algorithm == "ga_frozen":
        assert ai["ordering_seed"] is None
        assert ai["training_seed"] == 101
    else:
        assert ai["ordering_seed"] is None
        assert ai["training_seed"] is None


def test_stateless_isolation_between_two_matches(client: TestClient) -> None:
    match_a = client.post("/api/state", json={"moves": [3, 3]}).json()
    match_b = client.post("/api/state", json={"moves": [0, 6, 0]}).json()
    match_a_again = client.post("/api/state", json={"moves": [3, 3]}).json()

    assert match_a["board"] == match_a_again["board"]
    assert match_a["board"] != match_b["board"]
    assert match_a["position_id"] == match_a_again["position_id"]
    assert match_a["position_id"] != match_b["position_id"]
