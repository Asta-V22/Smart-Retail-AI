"""
Pytest suite for FastAPI endpoints.

Coverage:
  - Happy-path and invalid-input cases for all endpoints
  - Auth validation (401 on missing API key)
  - End-to-end routing
"""

import io
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
import numpy as np
import cv2

from app.main import app
from app.pipeline import ModelPipeline

HEADERS = {"X-API-Key": "dev-key-123"}

@pytest.fixture(scope="module")
def client():
    """Test client fixture that triggers FastAPI lifespan (loads models)."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def synthetic_image():
    """Create a blank 96x96 synthetic image (JPEG bytes)."""
    img = np.ones((96, 96, 3), dtype=np.uint8) * 200
    _, buffer = cv2.imencode(".jpg", img)
    return buffer.tobytes()


# --- Auth & System ---

def test_health_check(client):
    """Health check shouldn't require auth."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_missing_api_key(client):
    """All endpoints under / vision, nlp, chatbot should require auth."""
    response = client.get("/dashboard/stats")
    assert response.status_code == 401
    assert "missing API key" in response.json()["detail"]


# --- NLP: Sentiment ---

def test_analyze_sentiment_happy(client):
    response = client.post(
        "/analyze-sentiment",
        json={"text": "I absolutely love this product!"},
        headers=HEADERS,
    )
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "Positive"
    assert 0 <= data["confidence"] <= 1.0


def test_analyze_sentiment_invalid(client):
    """Empty text should fail Pydantic validation (422)."""
    response = client.post(
        "/analyze-sentiment",
        json={"text": ""},
        headers=HEADERS,
    )
    assert response.status_code == 422


# --- Chatbot ---

def test_chatbot_happy(client):
    response = client.post(
        "/chatbot",
        json={"message": "What are your store hours?"},
        headers=HEADERS,
    )
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "store_hours"
    assert data["method"] in ["rule", "ml"]
    assert "reply" in data


def test_chatbot_invalid(client):
    """Empty message should fail validation (422)."""
    response = client.post(
        "/chatbot",
        json={"message": ""},
        headers=HEADERS,
    )
    assert response.status_code == 422


# --- Vision: Product Classification ---

def test_classify_product_happy(client, synthetic_image):
    response = client.post(
        "/classify-product",
        files={"image": ("test.jpg", synthetic_image, "image/jpeg")},
        headers=HEADERS,
    )
    assert response.status_code == 200
    data = response.json()
    # Check shape/types, not specific values, as synthetic image is out-of-distribution
    assert data["category"] in ["T-shirt/top", "Trouser", "Dress", "Sneaker", "Bag"]
    assert 0 <= data["confidence"] <= 1.0


def test_classify_product_invalid(client):
    """Corrupted bytes should be handled (returns 400)."""
    response = client.post(
        "/classify-product",
        files={"image": ("bad.txt", b"not an image", "image/jpeg")},
        headers=HEADERS,
    )
    assert response.status_code == 400
    assert "Could not decode image" in response.text


# --- Vision: Face Recognition ---

@patch("face_recognition.face_encodings")
def test_face_pipeline_happy(mock_encodings, client, synthetic_image):
    """
    Test register -> recognize flow.
    We mock face_encodings to return a fixed 128-d vector so we don't need a real face photo.
    """
    mock_vector = np.random.rand(128)
    mock_encodings.return_value = [mock_vector]

    # 1. Register
    reg_res = client.post(
        "/register-face",
        data={"customer_name": "Test User"},
        files={"image": ("face.jpg", synthetic_image, "image/jpeg")},
        headers=HEADERS,
    )
    assert reg_res.status_code == 200
    assert reg_res.json()["status"] == "registered"

    # 2. Recognize (should match the just-registered face, distance = 0)
    rec_res = client.post(
        "/recognize-face",
        files={"image": ("face.jpg", synthetic_image, "image/jpeg")},
        headers=HEADERS,
    )
    assert rec_res.status_code == 200
    data = rec_res.json()
    assert data["status"] == "recognized"
    assert data["customer_id"] == "Test User"
    assert data["distance"] < 0.1  # should be exactly 0 since we use the same mocked vector


@patch("face_recognition.face_encodings")
def test_face_invalid_no_face(mock_encodings, client, synthetic_image):
    """If face_recognition returns [], the API should gracefully return no_face_detected."""
    mock_encodings.return_value = []

    res = client.post(
        "/recognize-face",
        files={"image": ("noface.jpg", synthetic_image, "image/jpeg")},
        headers=HEADERS,
    )
    assert res.status_code == 200
    assert res.json()["status"] == "no_face_detected"


# --- Dashboard ---

def test_dashboard_stats(client):
    response = client.get("/dashboard/stats", headers=HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert "total_visits" in data
    assert "unique_customers" in data
    assert "sentiment_breakdown" in data
