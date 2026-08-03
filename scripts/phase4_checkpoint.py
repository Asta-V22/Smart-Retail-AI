"""Phase 4 endpoint tests — tests all 5 endpoints + auth."""
import httpx
import json

BASE = "http://127.0.0.1:8000"
HEADERS = {"X-API-Key": "dev-key-123"}

print("=" * 60)
print("1. Health check (no auth)")
print("=" * 60)
r = httpx.get(f"{BASE}/health")
print(f"  Status: {r.status_code}")
print(f"  Body: {r.json()}")

print()
print("=" * 60)
print("2. Request WITHOUT API key -> expect 401")
print("=" * 60)
r = httpx.post(f"{BASE}/analyze-sentiment", json={"text": "test"})
print(f"  Status: {r.status_code}")
print(f"  Body: {r.json()}")

print()
print("=" * 60)
print("3. Sentiment analysis (with auth)")
print("=" * 60)
tests = [
    "I absolutely love this dress, perfect fit!",
    "Terrible quality, waste of money",
    "It was okay, nothing special",
]
for text in tests:
    r = httpx.post(f"{BASE}/analyze-sentiment", json={"text": text}, headers=HEADERS)
    data = r.json()
    print(f'  [{r.status_code}] "{text[:45]}" -> {data["label"]} ({data["confidence"]:.3f})')

print()
print("=" * 60)
print("4. Chatbot (with auth)")
print("=" * 60)
msgs = [
    "What are your store hours?",
    "I want to return this shirt",
    "asdfghjkl nonsense",
]
for msg in msgs:
    r = httpx.post(f"{BASE}/chatbot", json={"message": msg}, headers=HEADERS)
    data = r.json()
    print(f'  [{r.status_code}] "{msg[:35]}" -> intent={data["intent"]} method={data["method"]} conf={data["confidence"]:.3f}')

print()
print("=" * 60)
print("5. Product classification (with auth, using a test image)")
print("=" * 60)
import numpy as np
import cv2

# Create a simple test image (white 96x96)
test_img = np.ones((96, 96, 3), dtype=np.uint8) * 200
_, jpeg_bytes = cv2.imencode(".jpg", test_img)
files = {"image": ("test.jpg", jpeg_bytes.tobytes(), "image/jpeg")}
r = httpx.post(f"{BASE}/classify-product", files=files, headers=HEADERS)
data = r.json()
print(f'  [{r.status_code}] Synthetic image -> {data["category"]} ({data["confidence"]:.3f})')

print()
print("=" * 60)
print("6. Dashboard stats (with auth)")
print("=" * 60)
r = httpx.get(f"{BASE}/dashboard/stats", headers=HEADERS)
print(f"  Status: {r.status_code}")
print(f"  Body: {json.dumps(r.json(), indent=2)}")

print()
print("=" * 60)
print("PHASE 4 ENDPOINT TESTS COMPLETE")
print("=" * 60)
