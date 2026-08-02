"""
FastAPI entrypoint for the Smart Retail & Customer Intelligence Platform.

This module creates the FastAPI application instance, configures middleware,
and includes all API routers. In later phases, it will also initialize the
ModelPipeline singleton at startup via a lifespan handler so all trained models
are loaded once into memory rather than per-request (critical for latency).
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# --- App Configuration ---

app = FastAPI(
    title="Smart Retail & Customer Intelligence Platform",
    description=(
        "AI-powered retail microservice integrating computer vision "
        "(face recognition, product classification), NLP (sentiment analysis), "
        "and a hybrid rule-based + ML chatbot — all behind a single API."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow browser-based clients (Streamlit dashboard, etc.) to hit the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Health Check ---

@app.get("/health", tags=["system"])
async def health_check():
    """
    Basic liveness probe.  Returns 200 if the server process is running.
    Does *not* verify that models are loaded — that's what /readiness would do
    (stretch goal).
    """
    return {"status": "healthy", "version": app.version}
