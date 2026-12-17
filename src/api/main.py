"""
DataParse — FastAPI Application Entry Point

Bootstraps the FastAPI application, registers middleware, configures lifespan
events (database initialization, optional model preloading), and mounts routes.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from src.api.routes import router as documents_router
from src.config import (
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    DATABASE_DIR,
    PROCESSED_STORAGE_DIR,
    UPLOADS_DIR,
)
from src.database.session import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("dataparse.api")


# ── Lifespan Management ──────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Lifecycle event handler for FastAPI.
    Runs database migrations / table creation and optionally loads the neural
    inference engine into app state.
    """
    logger.info("Initializing DataParse application v%s …", APP_VERSION)

    # 1. Ensure required storage & database directories exist
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Initialize database schema
    logger.info("Initializing database tables …")
    init_db()
    logger.info("✓ Database initialized")

    # 3. Model Preloading
    # Preload the Stage 2 Qwen2.5-1.5B LLM Extractor
    # if present on disk and PRELOAD_MODEL is not explicitly "0".
    from pathlib import Path
    qwen_adapter = Path(__file__).resolve().parents[2] / "models" / "qwen2.5-receipt-adapter"
    preload_env = os.environ.get("PRELOAD_MODEL", "").strip().lower()
    preload_qwen = preload_env in ("1", "true", "yes") or (preload_env != "0" and qwen_adapter.exists())

    app.state.llm_extractor = None

    if preload_qwen:
        try:
            logger.info("Loading Stage 2 Qwen2.5-1.5B LLM extractor …")
            from src.model.llm_extractor import get_llm_extractor

            app.state.llm_extractor = get_llm_extractor(auto_load=True)
            if app.state.llm_extractor:
                logger.info("✓ Stage 2 Qwen2.5-1.5B model loaded successfully into app state")
        except Exception as e:
            logger.warning("Could not preload Qwen2.5-1.5B LLM extractor: %s", e)
    else:
        logger.info(
            "Model preloading skipped (set PRELOAD_MODEL=1 to preload on startup). "
            "On-demand loading or fallback OCR mode active."
        )

    yield

    logger.info("Shutting down DataParse application …")
    if getattr(app.state, "llm_extractor", None) is not None:
        del app.state.llm_extractor


# ── FastAPI App Instance ─────────────────────────────────────────────────────

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS Middleware ──────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ───────────────────────────────────────────────────────────────────

app.include_router(documents_router)


@app.get("/", summary="Root index")
def root_index():
    """Welcome endpoint with API documentation links."""
    return {
        "app": APP_NAME,
        "version": APP_VERSION,
        "description": APP_DESCRIPTION,
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/api/v1/health",
    }


@app.get("/health", summary="Top-level health check")
def top_level_health():
    """Redirect top-level /health to /api/v1/health."""
    return RedirectResponse(url="/api/v1/health", status_code=status.HTTP_307_TEMPORARY_REDIRECT)


# ── CLI runner ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    from src.config import API_HOST, API_PORT

    uvicorn.run("src.api.main:app", host=API_HOST, port=API_PORT, reload=True)
