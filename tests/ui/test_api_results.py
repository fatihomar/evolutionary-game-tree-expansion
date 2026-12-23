"""Tests for Stage 10 Step 5 pre-recorded Stage 9 results endpoint (/api/results)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.ui.app import create_app


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


def test_results_endpoint_matches_stage9_reference_values(client: TestClient) -> None:
    res = client.get("/api/results")
    assert res.status_code == 200
    data = res.json()

    assert data["source"] == "results/analysis/stage9_analysis_v1"
    assert len(data["summary_by_algorithm_depth"]) == 12
    assert len(data["depth_budget_analysis"]) == 6
    assert len(data["tournament_analysis"]) == 5
    assert len(data["training_convergence_by_generation"]) == 21
    assert len(data["ga_vs_handcrafted_by_phase"]) == 6

    # Reference verification checks (never fallbacks in app code)
    paired_d4 = {
        row["baseline"]: row
        for row in data["ga_paired_comparisons_by_depth"]
        if row["depth"] == 4
    }
    assert paired_d4["minimax"]["node_reduction_pct"] == pytest.approx(78.63, abs=0.05)
    assert paired_d4["minimax"]["speedup"] == pytest.approx(12.32, abs=0.05)
    assert paired_d4["handcrafted"]["node_reduction_pct"] == pytest.approx(0.55, abs=0.05)
    assert paired_d4["handcrafted"]["node_reduction_ci95_low"] == pytest.approx(-2.40, abs=0.05)
    assert paired_d4["handcrafted"]["node_reduction_ci95_high"] == pytest.approx(3.62, abs=0.05)

    generations = [row["generation"] for row in data["training_convergence_by_generation"]]
    assert generations == list(range(21))


def test_missing_results_returns_503_while_gameplay_stays_operational(
    tmp_path: Path,
) -> None:
    isolated_app = create_app(analysis_dir=tmp_path)
    isolated_client = TestClient(isolated_app)

    results_res = isolated_client.get("/api/results")
    assert results_res.status_code == 503
    assert "detail" in results_res.json()

    # Live gameplay must remain completely available
    state_res = isolated_client.post("/api/state", json={"moves": [3, 3]})
    assert state_res.status_code == 200
    assert state_res.json()["move_count"] == 2
