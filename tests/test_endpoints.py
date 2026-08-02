"""
Endpoint tests for the Smart Retail AI API.

Uses FastAPI's TestClient (backed by httpx) to send requests to each endpoint
and verify response status codes, shapes, and edge cases.

Stub — full test suite will be written in Phase 6 (Day 9).
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check():
    """Verify the /health endpoint returns 200 with expected shape."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data
