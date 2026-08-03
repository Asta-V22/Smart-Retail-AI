# Smart Retail & Customer Intelligence Platform

> AI-powered retail platform integrating computer vision (face recognition, product classification), NLP (sentiment analysis), and a hybrid chatbot — served through a single FastAPI microservice.

🚧 **Under construction** — see [BUILD_PLAN.md](../BUILD_PLAN.md) for the development roadmap.

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the API server
uvicorn app.main:app --reload --port 8000

# 4. In a new terminal, run the React frontend dashboard
cd frontend
npm install
npm run dev

# 5. Open the Dashboard and API Docs
# Dashboard: http://localhost:5173
# API Docs: http://localhost:8000/docs
```

## Project Structure

```
smart-retail-ai/
├── app/
│   ├── main.py            # FastAPI entrypoint
│   ├── schemas.py         # Pydantic request/response models
│   ├── pipeline.py        # Unified model loader (singleton)
│   ├── routers/           # API route handlers
│   ├── services/          # Business logic + ML inference
│   └── models/            # Trained model artifacts (.h5/.pkl)
├── notebooks/             # Colab-ready training notebooks
├── data/                  # Datasets + intents.json
├── tests/                 # pytest endpoint tests
├── requirements.txt
├── Dockerfile
└── README.md
```

## UI Panels (React SPA)

- **Dashboard**: Live aggregate stats and sentiment pie chart. Switches from baseline placeholder to live data upon the first sentiment call.
- **Chatbot**: Interactive chat window demonstrating the hybrid rule+ML router.
- **Product Classification**: Upload product images to view the predicted category and confidence.
- **Face Recognition**: Two-pane interface to register a new customer with a photo, and recognize returning customers.
- **Sentiment Analysis**: Text input for customer reviews, providing instant Positive/Negative/Neutral labeling.

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| POST | `/recognize-face` | Identify returning customers via face recognition |
| POST | `/classify-product` | Classify product images into categories |
| POST | `/analyze-sentiment` | Analyze sentiment of customer reviews |
| POST | `/chatbot` | Hybrid rule-based + ML chatbot |
| GET | `/dashboard/stats` | Aggregate visit + sentiment statistics |

## Tech Stack

- **API**: FastAPI + Pydantic
- **CV**: OpenCV, MobileNetV2 (TensorFlow/Keras), face_recognition (dlib)
- **NLP**: NLTK, scikit-learn (TF-IDF + LogReg), custom intents
- **Deploy**: Docker → Render/Railway

---

*Built as a B.Tech CSE capstone project.*
