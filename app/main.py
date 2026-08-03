"""
FastAPI entrypoint for the Smart Retail & Customer Intelligence Platform.

Startup flow:
  1. Lifespan handler creates a ModelPipeline and calls load_all()
  2. All 5 model artifacts are loaded into memory (fail-fast if missing)
  3. Pipeline is stored on app.state.pipeline
  4. Routers access it via request.app.state.pipeline
  5. API-key auth on all endpoints via dependency injection

Environment variables:
  SMART_RETAIL_API_KEY  — required API key for all endpoints (default: "dev-key-123")
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

from app.pipeline import ModelPipeline


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("smart-retail-ai")


# ---------------------------------------------------------------------------
# API Key Authentication
# ---------------------------------------------------------------------------
API_KEY = os.getenv("SMART_RETAIL_API_KEY", "dev-key-123")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str | None = Security(api_key_header)):
    """
    Dependency that checks the X-API-Key header on every request.

    Returns 401 if the key is missing or doesn't match.
    The default dev key is 'dev-key-123' — override via
    SMART_RETAIL_API_KEY env var in production.
    """
    if api_key is None or api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Provide X-API-Key header.",
        )
    return api_key


# ---------------------------------------------------------------------------
# Lifespan — eager model loading
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: load all models into memory via ModelPipeline.
    Shutdown: cleanup (currently no-op, but ready for future use).

    Why eager loading here (not lazy per-request):
      - Consistent latency on every request (no cold-start)
      - Fail-fast if any model file is missing/corrupt
      - No race condition on concurrent first-requests
    """
    logger.info("=" * 60)
    logger.info("STARTUP: Loading all model artifacts...")
    logger.info("=" * 60)

    pipeline = ModelPipeline()
    pipeline.load_all()
    app.state.pipeline = pipeline

    logger.info("=" * 60)
    logger.info("STARTUP COMPLETE — server ready to accept requests")
    logger.info("=" * 60)

    yield  # Server runs here

    logger.info("SHUTDOWN: Cleaning up...")


# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Smart Retail & Customer Intelligence Platform",
    description=(
        "AI-powered retail microservice integrating computer vision "
        "(face recognition, product classification), NLP (sentiment analysis), "
        "and a hybrid rule-based + ML chatbot — all behind a single API.\n\n"
        "**Authentication:** All endpoints require an `X-API-Key` header.\n"
        "Default dev key: `dev-key-123`"
    ),
    version="0.2.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow browser-based clients (React dashboard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:5174", "http://127.0.0.1:5174"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Include Routers (all protected by API key)
# ---------------------------------------------------------------------------
from app.routers import vision, nlp, chatbot

app.include_router(vision.router, dependencies=[Depends(verify_api_key)])
app.include_router(nlp.router, dependencies=[Depends(verify_api_key)])
app.include_router(chatbot.router, dependencies=[Depends(verify_api_key)])


# ---------------------------------------------------------------------------
# Health Check (no auth required)
# ---------------------------------------------------------------------------
@app.get("/health", tags=["system"])
async def health_check():
    """
    Basic liveness probe. Returns 200 if the server process is running.
    No API key required — intended for load balancer health checks.
    """
    return {"status": "healthy", "version": app.version}
