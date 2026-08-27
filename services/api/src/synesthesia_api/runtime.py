"""Environment-driven production app factory for the local launcher."""

from __future__ import annotations

import os

from fastapi import FastAPI

from .app import create_app


def create_runtime_app() -> FastAPI:
    static_root = os.environ.get("SYNESTHESIA_STATIC_ROOT")
    if not static_root:
        raise RuntimeError("SYNESTHESIA_STATIC_ROOT is required")
    return create_app(static_root=static_root)


__all__ = ["create_runtime_app"]
