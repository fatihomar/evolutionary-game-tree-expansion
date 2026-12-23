"""Tests for SPA static serving and strict JSON 404 separation for /api/* paths."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.ui.app import create_app


def test_spa_routes_serve_index_html_while_unknown_api_returns_json(
    tmp_path: Path,
) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text(
        "<!doctype html><html><body><div id='root'>EvoSearch SPA</div></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    client = TestClient(create_app(dist_dir=tmp_path))

    for spa_path in ("/", "/karsilastirma", "/sonuclar"):
        res = client.get(spa_path)
        assert res.status_code == 200
        assert "EvoSearch SPA" in res.text

    asset_res = client.get("/assets/app.js")
    assert asset_res.status_code == 200
    assert "console.log" in asset_res.text

    # Unknown API path MUST return JSON 404, NEVER HTML
    api_404 = client.get("/api/nonexistent/endpoint")
    assert api_404.status_code == 404
    assert api_404.headers["content-type"].startswith("application/json")
    assert "EvoSearch SPA" not in api_404.text
