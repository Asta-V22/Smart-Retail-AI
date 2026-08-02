"""
NLP router — handles sentiment analysis endpoint.

Endpoints:
  POST /analyze-sentiment  → returns sentiment label + confidence for input text

Stub — endpoint logic will be wired to the ModelPipeline in Phase 5.
"""

from fastapi import APIRouter

router = APIRouter(tags=["nlp"])
