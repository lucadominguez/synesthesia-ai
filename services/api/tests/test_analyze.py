"""Bare-bones synchronous analysis API tests."""

from __future__ import annotations

import hashlib

from fastapi.testclient import TestClient

from synesthesia_api.app import MAX_TEXT_CODEPOINTS, create_app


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
