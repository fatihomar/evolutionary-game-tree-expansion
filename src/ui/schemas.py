"""Strict Pydantic schemas for the EvoSearch AI FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

AlgorithmName = Literal[
    "minimax",
    "alphabeta_default",
    "random_ordering",
    "center_first",
    "handcrafted",
    "ga_frozen",
]


class CoordModel(BaseModel):
    row: int
    col: int


class StateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    moves: list[StrictInt] = Field(default_factory=list, max_length=42)


class AiMoveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    moves: list[StrictInt] = Field(default_factory=list, max_length=42)
    algorithm: AlgorithmName = "ga_frozen"
    depth: StrictInt = Field(default=4, ge=1, le=4)


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    moves: list[StrictInt] = Field(default_factory=list, max_length=42)
    depth: StrictInt = Field(default=4, ge=1, le=4)


class GameStateResponse(BaseModel):
    board: list[list[int]]
    moves: list[int]
    move_count: int
    legal_moves: list[int]
    last_move: CoordModel | None
    status: str
    winner: int | None
    is_terminal: bool
    is_draw: bool
    next_player: int | None
    winning_cells: list[CoordModel]
    position_id: str


class AiMoveMetricsModel(BaseModel):
    algorithm: AlgorithmName
    depth: int
    column: int
    row: int
    best_score: int
    visited_nodes: int
    evaluated_nodes: int
    expanded_nodes: int
    cutoffs: int
    elapsed_ms: float
    ordering_seed: int | None
    training_seed: int | None


class AiMoveResponse(BaseModel):
    state: GameStateResponse
    ai_move: AiMoveMetricsModel


class CompareEntryModel(BaseModel):
    algorithm: AlgorithmName
    best_move: int | None
    best_score: int
    visited_nodes: int
    evaluated_nodes: int
    expanded_nodes: int
    cutoffs: int
    elapsed_ms: float
    ordering_seed: int | None
    training_seed: int | None
    score_matches_minimax: bool
    move_matches_minimax: bool
    move_is_legal: bool
    move_is_optimal: bool
    verified_move_score: int | None
    node_reduction_vs_minimax_pct: float | None
    speedup_vs_minimax: float | None


class CompareResponse(BaseModel):
    measurement_scope: Literal["live_single_position"]
    state: GameStateResponse
    depth: int
    minimax_score: int
    minimax_move: int | None
    all_scores_match_minimax: bool
    all_moves_optimal: bool
    any_move_differs_with_equal_score: bool
    best_expanded_algorithms: list[AlgorithmName]
    best_time_algorithms: list[AlgorithmName]
    results: list[CompareEntryModel]


class HealthResponse(BaseModel):
    status: str
    algorithms: list[str]
    frozen_ga_loaded: bool
    max_depth: int
