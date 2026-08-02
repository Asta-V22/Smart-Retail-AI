# --- Stage 1: Build ---
# Using slim base to keep image small; installing system deps for dlib
# (compiled from source on Linux) and OpenCV.
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# In Docker we install dlib from source (not dlib-bin) for Linux compatibility.
# The requirements.txt uses dlib-bin for Windows local dev; here we swap it.
RUN pip install --no-cache-dir dlib && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
