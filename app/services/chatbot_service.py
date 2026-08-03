"""
Chatbot service — thin wrapper around ModelPipeline.

All model loading and intent management has been moved to pipeline.py.
This module exists for backward compatibility with scripts that import
get_chatbot_response directly.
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


def get_chatbot_response(message: str) -> dict:
    """Get chatbot response. Delegates to pipeline."""
    return _get_pipeline().get_chatbot_response(message)
