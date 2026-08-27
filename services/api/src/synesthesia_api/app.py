"""Bare-bones synchronous Synesthesia analysis API."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from synesthesia_worker.device_routing import auto_device_route

MAX_TEXT_CODEPOINTS = 2_000


class AnalyzerLike(Protocol):
    def health(self) -> dict[str, object]: ...

    def analyze(self, text: str, *, motion: bool) -> dict[str, object]: ...


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(min_length=1, max_length=MAX_TEXT_CODEPOINTS)
    motion: bool = False

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must contain a visible character")
        return value


class _LazyAnalyzer:
    def __init__(self) -> None:
        self._engine: AnalyzerLike | None = None

    def health(self) -> dict[str, object]:
        route = auto_device_route()
        return {
            "status": "ok",
            "model_loaded": self._engine is not None,
            "device_route": route.device,
            "device_reason": route.reason,
            "minimum_cuda_vram_bytes": route.minimum_cuda_vram_bytes,
        }

    def analyze(self, text: str, *, motion: bool) -> dict[str, object]:
        engine = self._engine
        if engine is None:
            from .analysis import AnalysisEngine

            engine = AnalysisEngine.from_environment()
            self._engine = engine
        return engine.analyze(text, motion=motion)


def create_app(
    *,
    analyzer: AnalyzerLike | None = None,
    static_root: str | Path | None = None,
) -> FastAPI:
    engine = analyzer or _LazyAnalyzer()
    application = FastAPI(title="Synesthesia AI", version="0.1.0")

    @application.get("/healthz")
    def health() -> dict[str, object]:
        return engine.health()

    @application.post("/v1/analyze")
    def analyze(request: AnalyzeRequest) -> dict[str, object]:
        try:
            return engine.analyze(request.text, motion=request.motion)
        except (RuntimeError, ValueError, TypeError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    if static_root is not None:
        root = Path(static_root).expanduser().resolve()
        if not (root / "index.html").is_file():
            raise ValueError("static root must contain index.html")
        assets = root / "assets"
        if assets.is_dir():
            application.mount("/assets", StaticFiles(directory=assets), name="assets")

        @application.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(root / "index.html")

    return application


app = create_app()


__all__ = ["MAX_TEXT_CODEPOINTS", "AnalyzeRequest", "app", "create_app"]
