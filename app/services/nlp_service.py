"""
NLP service — thin wrapper around ModelPipeline.

All model loading has been moved to pipeline.py. This module exists
for backward compatibility with scripts that import analyze_sentiment
directly. For the FastAPI layer, routers call pipeline methods directly.
"""

from app.pipeline import ModelPipeline

_pipeline: ModelPipeline | None = None


def _get_pipeline() -> ModelPipeline:
    """Get or lazily create a pipeline for standalone (non-FastAPI) usage."""
    global _pipeline
    if _pipeline is None:
        _pipeline = ModelPipeline()
        _pipeline.load_all()
    return _pipeline


def set_pipeline(pipeline: ModelPipeline) -> None:
    """Set the shared pipeline instance (called from FastAPI startup)."""
    global _pipeline
    _pipeline = pipeline


def analyze_sentiment(text: str) -> tuple[str, float]:
    """Analyse text sentiment. Delegates to pipeline."""
    return _get_pipeline().analyze_sentiment(text)
