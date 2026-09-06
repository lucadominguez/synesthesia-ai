"""Bare-bones synchronous analysis API tests."""

from __future__ import annotations

import hashlib

from fastapi.testclient import TestClient

from synesthesia_api.app import MAX_TEXT_CODEPOINTS, create_app
from synesthesia_api.runtime import create_runtime_app


class StubAnalyzer:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, bool]] = []

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "model_loaded": False,
            "device_route": "cpu",
        }

    def analyze(self, text: str, *, motion: bool) -> dict[str, object]:
        self.calls.append((text, motion))
        if self.fail:
            raise RuntimeError("real inference unavailable")
        digest = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
        return {
            "source_sha256": digest,
            "model": {"mode": "real"},
            "device": {"requested": "cpu"},
            "policy_version": "tribe-summary-typography-0.1.0",
            "spans": [],
            "provenance": [],
        }


def test_health_does_not_load_model() -> None:
    analyzer = StubAnalyzer()
    client = TestClient(create_app(analyzer=analyzer))

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": False,
        "device_route": "cpu",
    }
    assert analyzer.calls == []


def test_analyze_accepts_short_text_and_preserves_motion_flag() -> None:
    analyzer = StubAnalyzer()
    client = TestClient(create_app(analyzer=analyzer))

    response = client.post("/v1/analyze", json={"text": "Alpha beta", "motion": False})

    assert response.status_code == 200
    assert response.json()["model"]["mode"] == "real"
    assert analyzer.calls == [("Alpha beta", False)]


def test_empty_or_over_limit_text_fails_before_inference() -> None:
    analyzer = StubAnalyzer()
    client = TestClient(create_app(analyzer=analyzer))

    empty = client.post("/v1/analyze", json={"text": "", "motion": False})
    large = client.post(
        "/v1/analyze",
        json={"text": "x" * (MAX_TEXT_CODEPOINTS + 1), "motion": False},
    )

    assert empty.status_code == 422
    assert large.status_code == 422
    assert analyzer.calls == []


def test_inference_error_returns_no_style_payload() -> None:
    analyzer = StubAnalyzer(fail=True)
    client = TestClient(create_app(analyzer=analyzer))

    response = client.post("/v1/analyze", json={"text": "Alpha", "motion": False})

    assert response.status_code == 503
    assert response.json() == {"detail": "real inference unavailable"}
    assert "spans" not in response.json()


def test_built_static_page_and_assets_are_served(tmp_path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text(
        "<!doctype html><title>Synesthesia AI</title><button>Analyze</button>",
        encoding="utf-8",
    )
    (tmp_path / "assets" / "app.css").write_text("body{}", encoding="utf-8")
    client = TestClient(create_app(analyzer=StubAnalyzer(), static_root=tmp_path))

    page = client.get("/")
    asset = client.get("/assets/app.css")

    assert page.status_code == 200
    assert page.headers.get("cache-control") == "no-cache"
    assert "Synesthesia AI" in page.text
    assert "Analyze" in page.text
    assert asset.status_code == 200
    assert asset.text == "body{}"


def test_runtime_factory_reads_static_root_environment(tmp_path, monkeypatch) -> None:
    (tmp_path / "index.html").write_text(
        "<!doctype html><button>Analyze live</button>", encoding="utf-8"
    )
    monkeypatch.setenv("SYNESTHESIA_STATIC_ROOT", str(tmp_path))

    client = TestClient(create_runtime_app())

    assert client.get("/").status_code == 200
    assert "Analyze live" in client.get("/").text
