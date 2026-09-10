"""DataParse FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1.documents import router as documents_router
from backend.app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    description="Intelligent Receipt & Invoice Processor — "
    "Hybrid Layout-Aware Architecture for 99%+ accurate financial data extraction.",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# --- CORS Middleware (allow frontend dev server) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- API Routers ---
app.include_router(documents_router, prefix="/api/v1")


@app.get("/health", tags=["System"])
def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy",
        "app": settings.app_name,
        "version": "0.1.0",
        "env": settings.app_env,
    }
