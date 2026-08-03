"""
Computer Vision service — thin wrapper around ModelPipeline.

All model loading and state management has been moved to pipeline.py.
These functions exist for backward compatibility with scripts (Phase 2
checkpoint, etc.) that import directly from cv_service. For the FastAPI
layer, routers call pipeline methods directly.

For new code, prefer pipeline.classify_product() etc.
"""

from app.pipeline import ModelPipeline

# Shared pipeline instance — set by the FastAPI lifespan handler,
# or initialized here for standalone script usage.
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


# --- Delegating public API ---

def classify_product(image_bytes: bytes) -> tuple[str, float]:
    """Classify a product image. Delegates to pipeline."""
    return _get_pipeline().classify_product(image_bytes)


def register_face(image_bytes: bytes, customer_name: str) -> dict:
    """Register a face. Delegates to pipeline."""
    return _get_pipeline().register_face(image_bytes, customer_name)


def recognize_face(image_bytes: bytes) -> dict:
    """Recognize a face. Delegates to pipeline."""
    return _get_pipeline().recognize_face(image_bytes)


def get_visit_log() -> list[dict]:
    """Return the visit log. Delegates to pipeline."""
    return _get_pipeline().visit_log.copy()
