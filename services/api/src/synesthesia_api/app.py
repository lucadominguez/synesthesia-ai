"""Bare-bones synchronous Synesthesia analysis API."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from threading import Lock
from typing import Protocol

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from synesthesia_worker.device_routing import auto_device_route
from synesthesia_worker.tribe.alignment import _source_tokens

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
        if any(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in value):
            raise ValueError("text contains unsupported control characters")
        words = _source_tokens(value)
        if not words or len(words) > 120:
            raise ValueError("Use between 1 and 120 words per passage")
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
    application = FastAPI(title="Synesthesia AI", version="0.2.0")
    inference_lock = Lock()

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # Never echo pasted input (including malformed Unicode) in error payloads.
        return JSONResponse(status_code=422, content={"detail": "; ".join(item["msg"] for item in error.errors())})

    @application.get("/healthz")
    def health() -> dict[str, object]:
        return engine.health()

    @application.post("/v1/analyze")
    def analyze(request: AnalyzeRequest) -> dict[str, object]:
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="Another passage is being analyzed. Retry shortly.", headers={"Retry-After": "30"})
        try:
            return engine.analyze(request.text, motion=request.motion)
        except (RuntimeError, ValueError, TypeError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        finally:
            inference_lock.release()

    from .research_routes import install_research
    install_research(application, engine, inference_lock)

    if static_root is not None:
        root = Path(static_root).expanduser().resolve()
        if not (root / "index.html").is_file():
            raise ValueError("static root must contain index.html")
        assets = root / "assets"
        if assets.is_dir():
            application.mount("/assets", StaticFiles(directory=assets), name="assets")

        @application.get('/research', include_in_schema=False)
        def research_index() -> FileResponse:
            if not (root / 'research.html').is_file():
                raise HTTPException(404, 'Research reader has not been built.')
            return FileResponse(root / 'research.html', headers={'Cache-Control': 'no-cache'})

        @application.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})

    return application


app = create_app()


__all__ = ["MAX_TEXT_CODEPOINTS", "AnalyzeRequest", "app", "create_app"]
