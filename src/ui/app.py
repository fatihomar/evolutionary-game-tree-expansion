"""FastAPI application for EvoSearch AI Interactive Game & Comparison Dashboard."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.experiments.runner import ALGORITHMS
from src.ui.results_loader import (
    DEFAULT_ANALYSIS_RELPATH,
    Stage9ResultsError,
    load_stage9_results,
)
from src.ui.schemas import (
    AiMoveRequest,
    AiMoveResponse,
    CompareRequest,
    CompareResponse,
    GameStateResponse,
    HealthResponse,
    StateRequest,
)
from src.ui.service import (
    MAX_DEPTH,
    InvalidGameRequestError,
    compare_all_algorithms,
    compute_and_apply_ai_move,
    get_frozen_ga_weights,
    replay_game,
    serialize_game_state,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST_DIR = REPO_ROOT / "frontend" / "dist"


def create_app(
    dist_dir: Path | None = None,
    analysis_dir: Path | None = None,
) -> FastAPI:
    """Create the FastAPI app with stateless /api endpoints and optional SPA static serving."""
    resolved_analysis_dir = (
        analysis_dir if analysis_dir is not None else REPO_ROOT / DEFAULT_ANALYSIS_RELPATH
    )
    application = FastAPI(
        title="EvoSearch AI API",
        version="1.0.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    @application.get("/api/health", response_model=HealthResponse)
    def health() -> dict[str, object]:
        ga_loaded = True
        try:
            get_frozen_ga_weights()
        except Exception:
            ga_loaded = False
        return {
            "status": "ok",
            "algorithms": list(ALGORITHMS),
            "frozen_ga_loaded": ga_loaded,
            "max_depth": MAX_DEPTH,
        }

    @application.post("/api/state", response_model=GameStateResponse)
    def get_state(payload: StateRequest) -> dict[str, object]:
        try:
            game, validated = replay_game(payload.moves)
        except InvalidGameRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return serialize_game_state(game, validated)

    @application.post("/api/ai-move", response_model=AiMoveResponse)
    def ai_move(payload: AiMoveRequest) -> dict[str, object]:
        try:
            return compute_and_apply_ai_move(
                payload.moves,
                algorithm=payload.algorithm,
                depth=payload.depth,
            )
        except InvalidGameRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail="Dondurulmuş GA ağırlık dosyası bulunamadı.",
            ) from exc

    @application.post("/api/compare", response_model=CompareResponse)
    def compare(payload: CompareRequest) -> dict[str, object]:
        try:
            return compare_all_algorithms(payload.moves, depth=payload.depth)
        except InvalidGameRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail="Dondurulmuş GA ağırlık dosyası bulunamadı.",
            ) from exc

    @application.get("/api/results")
    def get_results() -> dict[str, object]:
        try:
            return load_stage9_results(resolved_analysis_dir)
        except Stage9ResultsError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Explicitly reject unknown /api/* paths with JSON 404 before any static SPA fallback
    @application.api_route(
        "/api/{rest_of_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        include_in_schema=False,
    )
    def api_not_found(rest_of_path: str) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"detail": f"Bilinmeyen API yolu: /api/{rest_of_path}"},
        )

    static_root = dist_dir if dist_dir is not None else FRONTEND_DIST_DIR
    index_file = static_root / "index.html"
    assets_dir = static_root / "assets"

    if index_file.is_file():
        if assets_dir.is_dir():
            application.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @application.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            candidate = (static_root / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and static_root.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            return FileResponse(index_file)

    return application


app = create_app()
