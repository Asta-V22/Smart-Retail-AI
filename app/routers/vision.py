"""
Vision router — handles face recognition and product classification endpoints.

Endpoints:
  POST /recognize-face     → identify a returning customer or flag new visitor
  POST /classify-product   → classify a product image into a category
  GET  /dashboard/stats    → aggregate visit + sentiment statistics

Stub — endpoint logic will be wired to the ModelPipeline in Phase 5.
"""

from fastapi import APIRouter

router = APIRouter(tags=["vision"])
