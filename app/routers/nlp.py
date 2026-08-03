"""
NLP router — sentiment analysis endpoint.

Endpoint:
  POST /analyze-sentiment → returns sentiment label + confidence for input text
"""

from fastapi import APIRouter, Request

from app.schemas import SentimentRequest, SentimentResponse

router = APIRouter(tags=["nlp"])


@router.post(
    "/analyze-sentiment",
    response_model=SentimentResponse,
    summary="Analyse text sentiment",
    description="Returns Positive/Negative/Neutral label with confidence score.",
)
async def analyze_sentiment(request: Request, body: SentimentRequest):
    pipeline = request.app.state.pipeline
    label, confidence = pipeline.analyze_sentiment(body.text)
    return SentimentResponse(label=label, confidence=confidence)
