"""Transformer X-ray API.

The model loads in a background thread, so the server answers straight away.
Until loading finishes, /api/health returns 503 and Docker marks the container
"starting"; after that it returns 200 and the container becomes "healthy".
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .schemas import Health, ScanRequest, ScanResponse

log = logging.getLogger("xray")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MODEL_NAME = os.getenv("MODEL_NAME", "distilbert-base-uncased")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "48"))
CORS_ORIGINS = [o for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:8080").split(",") if o]


def default_loader() -> Any:
    from .engine import XrayEngine

    return XrayEngine(MODEL_NAME, MAX_TOKENS)


class EngineHolder:
    """Holds the model and tracks whether it's loading, ready or broken."""

    def __init__(self, loader: Callable[[], Any], model_name: str):
        self.loader = loader
        self.model_name = model_name
        self.engine: Any = None
        self.error: str | None = None
        self.lock = threading.Lock()  # one forward pass at a time keeps memory flat

    def load(self) -> None:
        try:
            log.info("Loading model %s ...", self.model_name)
            self.engine = self.loader()
            log.info("Model ready")
        except Exception as exc:  # surface the reason in /api/health
            log.exception("Model failed to load")
            self.error = f"{type(exc).__name__}: {exc}"

    def scan(self, text: str) -> dict:
        with self.lock:
            return self.engine.scan(text)


def create_app(loader: Callable[[], Any] = default_loader, model_name: str = MODEL_NAME, background: bool = True) -> FastAPI:
    holder = EngineHolder(loader, model_name)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if background:
            threading.Thread(target=holder.load, daemon=True).start()
        else:
            holder.load()
        yield

    app = FastAPI(title="Transformer X-ray API", version="1.0.0", lifespan=lifespan)
    app.state.holder = holder
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/api/health", response_model=Health)
    def health():
        if holder.error:
            return JSONResponse(status_code=503, content={"status": "error", "model": model_name, "detail": holder.error})
        if holder.engine is None:
            return JSONResponse(status_code=503, content={"status": "loading", "model": model_name})
        return {"status": "ready", "model": model_name}

    @app.post("/api/scan", response_model=ScanResponse)
    async def scan(req: ScanRequest):
        if holder.engine is None:
            raise HTTPException(status_code=503, detail="The model is still loading. Try again in a few seconds.")
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=422, detail="Type a sentence to scan.")
        return await run_in_threadpool(holder.scan, text)

    return app


app = create_app()
