"""
Pydantic models for API request/response validation.

Each endpoint in the API has a corresponding response (and sometimes request)
model defined here.  FastAPI uses these for:
  1. Automatic request validation (rejects malformed input with 422)
  2. Response serialization (guarantees the JSON shape clients expect)
  3. Auto-generated Swagger/OpenAPI docs at /docs

Stub — full models will be implemented in Phase 5.
"""

from pydantic import BaseModel


# --- Vision Responses ---

class FaceRecognitionResponse(BaseModel):
    """Response from /recognize-face endpoint."""
    customer_id: str | None = None
    status: str  # "recognized", "new_visitor", or "no_face_detected"
    confidence: float | None = None
    timestamp: str | None = None


class ProductClassificationResponse(BaseModel):
    """Response from /classify-product endpoint."""
    category: str
    confidence: float


# --- NLP ---

class SentimentRequest(BaseModel):
    """Request body for /analyze-sentiment."""
    text: str


class SentimentResponse(BaseModel):
    """Response from /analyze-sentiment endpoint."""
    label: str  # "Positive", "Negative", or "Neutral"
    confidence: float


# --- Chatbot ---

class ChatbotRequest(BaseModel):
    """Request body for /chatbot."""
    message: str


class ChatbotResponse(BaseModel):
    """Response from /chatbot endpoint."""
    reply: str
    intent: str | None = None
    confidence: float | None = None


# --- Dashboard ---

class DashboardStats(BaseModel):
    """Aggregated statistics for /dashboard/stats."""
    total_visits: int = 0
    unique_customers: int = 0
    sentiment_breakdown: dict = {}
    recent_visits: list = []
