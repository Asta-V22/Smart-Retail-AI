"""
Vision router — face recognition + product classification + dashboard.

Endpoints:
  POST /recognize-face   → identify a returning customer or flag new visitor
  POST /classify-product → classify a product image into a category
  GET  /dashboard/stats  → aggregate visit + sentiment statistics
"""

from fastapi import APIRouter, File, Form, UploadFile, Request, HTTPException

from app.schemas import (
    FaceRecognitionResponse,
    FaceRegisterResponse,
    ProductClassificationResponse,
    DashboardStats,
)

router = APIRouter(tags=["vision"])


@router.post(
    "/recognize-face",
    response_model=FaceRecognitionResponse,
    summary="Recognize a face",
    description="Upload a photo to identify a returning customer or flag a new visitor.",
)
async def recognize_face(
    request: Request,
    image: UploadFile = File(..., description="Photo containing a face (JPEG/PNG)"),
):
    pipeline = request.app.state.pipeline
    image_bytes = await image.read()
    try:
        result = pipeline.recognize_face(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return FaceRecognitionResponse(**result)


@router.post(
    "/register-face",
    response_model=FaceRegisterResponse,
    summary="Register a new face",
    description="Upload a photo and provide a name to register a new customer.",
)
async def register_face(
    request: Request,
    image: UploadFile = File(..., description="Photo containing a face (JPEG/PNG)"),
    customer_name: str = Form(..., description="Name/ID to associate with this face"),
):
    pipeline = request.app.state.pipeline
    image_bytes = await image.read()
    try:
        result = pipeline.register_face(image_bytes, customer_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return FaceRegisterResponse(**result)


@router.post(
    "/classify-product",
    response_model=ProductClassificationResponse,
    summary="Classify a product image",
    description="Upload a product photo to classify it into one of 5 categories.",
)
async def classify_product(
    request: Request,
    image: UploadFile = File(..., description="Product image (JPEG/PNG)"),
):
    pipeline = request.app.state.pipeline
    image_bytes = await image.read()
    try:
        category, confidence = pipeline.classify_product(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return ProductClassificationResponse(category=category, confidence=confidence)


@router.get(
    "/dashboard/stats",
    response_model=DashboardStats,
    summary="Dashboard statistics",
    description="Aggregate visit counts, unique customers, and sentiment breakdown.",
)
async def dashboard_stats(request: Request):
    pipeline = request.app.state.pipeline
    stats = pipeline.get_dashboard_stats()
    return DashboardStats(**stats)
