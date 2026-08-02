"""
Chatbot router — handles the hybrid rule-based + ML chatbot endpoint.

Endpoints:
  POST /chatbot  → returns a bot reply for the given user message

Stub — endpoint logic will be wired to the ModelPipeline in Phase 5.
"""

from fastapi import APIRouter

router = APIRouter(tags=["chatbot"])
