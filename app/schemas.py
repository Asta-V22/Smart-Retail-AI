"""
Pydantic models for API request/response validation.

Each endpoint has a corresponding response (and sometimes request) model.
FastAPI uses these for:
  1. Automatic request validation (rejects malformed input with 422)
  2. Response serialization (guarantees the JSON shape clients expect)
  3. Auto-generated Swagger/OpenAPI docs at /docs
"""

from pydantic import BaseModel, Field


# --- Vision Responses ---

class FaceRecognitionResponse(BaseModel):
    """Response from /recognize-face endpoint."""
    status: str = Field(..., description="'recognized', 'new_visitor', or 'no_face_detected'")
    customer_id: str | None = Field(None, description="Matched customer name/ID")
    confidence: float | None = Field(None, description="1.0 - distance (higher = more similar)")
    distance: float | None = Field(None, description="Raw Euclidean distance (lower = more similar, threshold 0.6)")
    timestamp: str | None = None


class FaceRegisterResponse(BaseModel):
    """Response from /recognize-face when registering a new face."""
    status: str = Field(..., description="'registered' or 'no_face_detected'")
    customer_name: str | None = None


class ProductClassificationResponse(BaseModel):
    """Response from /classify-product endpoint."""
    category: str
    confidence: float


# --- NLP ---

class SentimentRequest(BaseModel):
    """Request body for /analyze-sentiment."""
    text: str = Field(..., min_length=1, description="Text to analyse for sentiment")


class SentimentResponse(BaseModel):
    """Response from /analyze-sentiment endpoint."""
    label: str = Field(..., description="'Positive', 'Negative', or 'Neutral'")
    confidence: float


# --- Chatbot ---

class ChatbotRequest(BaseModel):
    """Request body for /chatbot."""
    message: str = Field(..., min_length=1, description="User's chat message")


class ChatbotResponse(BaseModel):
    """Response from /chatbot endpoint."""
    reply: str
    intent: str
    confidence: float
    method: str = Field(..., description="'rule', 'ml', or 'fallback'")


# --- Dashboard ---

class DashboardStats(BaseModel):
    """Aggregated statistics for /dashboard/stats."""
    total_visits: int = 0
    unique_customers: int = 0
    sentiment_breakdown: dict = {}
    recent_visits: list = []
