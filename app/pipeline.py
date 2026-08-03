"""
Unified model pipeline — loads ALL trained artifacts once at startup.

Why eager loading at startup (not lazy-per-request):
  1. Consistent latency: every request gets the same response time —
     no cold-start penalty on the first call to each service.
  2. Fail-fast: if ANY model file is missing or corrupt, the server
     refuses to start and logs the error immediately, rather than
     silently breaking on the first user request.
  3. No race condition: with lazy loading, two concurrent first-requests
     can both try to load, wasting memory. Eager loading is sequential.
  4. Single source of truth: one pipeline instance holds all state;
     services are stateless functions that receive the pipeline.

Usage:
  pipeline = ModelPipeline()
  pipeline.load_all()       # Called once in FastAPI lifespan
  app.state.pipeline = pipeline

  # In endpoints:
  pipeline = request.app.state.pipeline
  label, conf = pipeline.classify_product(image_bytes)
"""

import json
import os
import pickle
import random
import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import joblib

from app.services.cv_utils import preprocess_for_mobilenet
from app.services.text_utils import clean_text


logger = logging.getLogger("smart-retail-ai.pipeline")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_MODELS_DIR = Path(__file__).resolve().parent / "models"
_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PRODUCT_CLASSES = ["T-shirt/top", "Trouser", "Dress", "Sneaker", "Bag"]
FACE_DISTANCE_THRESHOLD = 0.6
CHATBOT_CONFIDENCE_THRESHOLD = 0.4

CHATBOT_FALLBACK_RESPONSE = (
    "I'm not quite sure I understand your question. "
    "Let me connect you with a human agent who can help. "
    "You can also reach us at 1-800-SMART-RETAIL or support@smartretail.com."
)


class ModelPipeline:
    """
    Centralised model manager.  Loads all 5 model artifacts once and
    exposes inference methods for each endpoint.

    Attributes
    ----------
    product_model : tf.keras.Model
        MobileNetV2 frozen-base classifier for 5 product categories.
    face_db : dict
        {"encodings": list[np.ndarray], "names": list[str]}
    sentiment_model : sklearn estimator
        Logistic Regression trained on TF-IDF features.
    sentiment_vectorizer : TfidfVectorizer
        Fitted TF-IDF vectoriser for sentiment.
    chatbot_model : sklearn estimator
        Logistic Regression for intent classification.
    chatbot_vectorizer : TfidfVectorizer
        Fitted TF-IDF vectoriser for chatbot intents.
    intents : list[dict]
        Parsed intents.json with keyword rules and response templates.
    """

    def __init__(self):
        self.product_model = None
        self.face_db: dict = {"encodings": [], "names": []}
        self.sentiment_model = None
        self.sentiment_vectorizer = None
        self.chatbot_model = None
        self.chatbot_vectorizer = None
        self.intents: list[dict] = []

        # Runtime state (in-memory, resets on restart)
        self.visit_log: list[dict] = []
        self.sentiment_log: list[dict] = []

        # Chatbot helper lookups (built from intents.json)
        self._keyword_rules: dict[str, list[str]] = {}
        self._response_map: dict[str, list[str]] = {}

    # -------------------------------------------------------------------
    # Loading
    # -------------------------------------------------------------------

    def load_all(self) -> None:
        """Load all model artifacts.  Call once at startup."""
        logger.info("Loading all model artifacts...")

        self._load_product_model()
        self._load_face_db()
        self._load_sentiment_model()
        self._load_chatbot_model()
        self._load_intents()

        logger.info("All models loaded successfully.")

    def _load_product_model(self) -> None:
        path = _MODELS_DIR / "product_classifier.h5"
        if not path.exists():
            raise FileNotFoundError(f"Product classifier not found: {path}")
        import tensorflow as tf
        self.product_model = tf.keras.models.load_model(str(path))
        logger.info(f"  [1/5] Product classifier loaded ({path.stat().st_size / 1e6:.1f} MB)")

    def _load_face_db(self) -> None:
        path = _MODELS_DIR / "face_db.pkl"
        if path.exists():
            with open(path, "rb") as f:
                self.face_db = pickle.load(f)
            n = len(self.face_db.get("names", []))
            logger.info(f"  [2/5] Face database loaded ({n} people)")
        else:
            self.face_db = {"encodings": [], "names": []}
            logger.info("  [2/5] Face database: empty (no face_db.pkl found)")

    def _load_sentiment_model(self) -> None:
        model_path = _MODELS_DIR / "sentiment_model.pkl"
        vec_path = _MODELS_DIR / "vectorizer.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Sentiment model not found: {model_path}")
        if not vec_path.exists():
            raise FileNotFoundError(f"Sentiment vectoriser not found: {vec_path}")
        self.sentiment_model = joblib.load(str(model_path))
        self.sentiment_vectorizer = joblib.load(str(vec_path))
        logger.info(f"  [3/5] Sentiment model loaded (LogReg + TF-IDF)")

    def _load_chatbot_model(self) -> None:
        model_path = _MODELS_DIR / "chatbot_model.pkl"
        vec_path = _MODELS_DIR / "chatbot_vectorizer.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Chatbot model not found: {model_path}")
        if not vec_path.exists():
            raise FileNotFoundError(f"Chatbot vectoriser not found: {vec_path}")
        self.chatbot_model = joblib.load(str(model_path))
        self.chatbot_vectorizer = joblib.load(str(vec_path))
        logger.info(f"  [4/5] Chatbot model loaded (LogReg + TF-IDF)")

    def _load_intents(self) -> None:
        intents_path = _DATA_DIR / "intents.json"
        if not intents_path.exists():
            raise FileNotFoundError(f"Intents file not found: {intents_path}")
        with open(intents_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.intents = data["intents"]

        # Build keyword rules and response lookup
        self._keyword_rules.clear()
        self._response_map.clear()
        for intent in self.intents:
            tag = intent["tag"]
            keywords = [kw.lower() for kw in intent.get("keywords", [])]
            if keywords:
                self._keyword_rules[tag] = keywords
            self._response_map[tag] = intent["responses"]
        logger.info(f"  [5/5] Intents loaded ({len(self.intents)} intents)")

    # -------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------

    @staticmethod
    def _decode_image(image_bytes: bytes) -> np.ndarray:
        """Decode raw image bytes to a BGR numpy array (OpenCV format)."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode image — check that the file is a valid image.")
        return image

    def _save_face_db(self) -> None:
        """Persist the current face database to pickle."""
        path = _MODELS_DIR / "face_db.pkl"
        os.makedirs(path.parent, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.face_db, f)

    def _chatbot_rule_match(self, message: str) -> str | None:
        """Check if message matches any keyword rules. Returns intent tag or None."""
        msg_lower = message.lower()
        # Sort by keyword length (longest first) for specificity
        all_rules = []
        for tag, keywords in self._keyword_rules.items():
            for kw in keywords:
                all_rules.append((len(kw), kw, tag))
        all_rules.sort(reverse=True)

        for _, keyword, tag in all_rules:
            if keyword in msg_lower:
                return tag
        return None

    # -------------------------------------------------------------------
    # Inference: Product Classification
    # -------------------------------------------------------------------

    def classify_product(self, image_bytes: bytes) -> tuple[str, float]:
        """
        Classify a product image into one of 5 categories.

        Returns (category_name, confidence).
        """
        image = self._decode_image(image_bytes)
        processed = preprocess_for_mobilenet(image)
        predictions = self.product_model.predict(processed, verbose=0)
        class_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][class_idx])
        return PRODUCT_CLASSES[class_idx], confidence

    # -------------------------------------------------------------------
    # Inference: Face Recognition
    # -------------------------------------------------------------------

    def register_face(self, image_bytes: bytes, customer_name: str) -> dict:
        """Register a new face. Returns status dict."""
        import face_recognition

        image = self._decode_image(image_bytes)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb)

        if not encodings:
            return {"status": "no_face_detected"}

        self.face_db["encodings"].append(encodings[0])
        self.face_db["names"].append(customer_name)
        self._save_face_db()

        return {"status": "registered", "customer_name": customer_name}

    def recognize_face(self, image_bytes: bytes) -> dict:
        """
        Recognize a face against stored encodings.

        Returns dict with status, customer_id, confidence, distance, timestamp.
        confidence = 1.0 - distance (higher = better match).
        Threshold: distance <= 0.6.
        """
        import face_recognition

        image = self._decode_image(image_bytes)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb)

        if not encodings:
            return {
                "status": "no_face_detected",
                "customer_id": None,
                "confidence": None,
                "distance": None,
                "timestamp": None,
            }

        timestamp = datetime.now().isoformat()

        if not self.face_db["encodings"]:
            self.visit_log.append({"customer_id": "new_visitor", "timestamp": timestamp})
            return {
                "status": "new_visitor",
                "customer_id": None,
                "confidence": None,
                "distance": None,
                "timestamp": timestamp,
            }

        distances = face_recognition.face_distance(
            self.face_db["encodings"], encodings[0]
        )
        best_idx = int(np.argmin(distances))
        best_distance = float(distances[best_idx])

        if best_distance <= FACE_DISTANCE_THRESHOLD:
            customer_name = self.face_db["names"][best_idx]
            confidence = round(1.0 - best_distance, 4)
            self.visit_log.append({"customer_id": customer_name, "timestamp": timestamp})
            return {
                "status": "recognized",
                "customer_id": customer_name,
                "confidence": confidence,
                "distance": round(best_distance, 4),
                "timestamp": timestamp,
            }
        else:
            self.visit_log.append({"customer_id": "new_visitor", "timestamp": timestamp})
            return {
                "status": "new_visitor",
                "customer_id": None,
                "confidence": None,
                "distance": round(best_distance, 4),
                "timestamp": timestamp,
            }

    # -------------------------------------------------------------------
    # Inference: Sentiment Analysis
    # -------------------------------------------------------------------

    def analyze_sentiment(self, text: str) -> tuple[str, float]:
        """
        Analyse text sentiment.

        Returns (label, confidence) where label is Positive/Negative/Neutral.
        """
        cleaned = clean_text(text)
        X = self.sentiment_vectorizer.transform([cleaned])
        probabilities = self.sentiment_model.predict_proba(X)[0]
        predicted_idx = int(np.argmax(probabilities))
        predicted_label = self.sentiment_model.classes_[predicted_idx]
        confidence = float(probabilities[predicted_idx])

        # Log for dashboard
        self.sentiment_log.append({
            "text_preview": text[:100],
            "label": predicted_label,
            "confidence": round(confidence, 4),
            "timestamp": datetime.now().isoformat(),
        })

        return predicted_label, round(confidence, 4)

    # -------------------------------------------------------------------
    # Inference: Chatbot
    # -------------------------------------------------------------------

    def get_chatbot_response(self, message: str) -> dict:
        """
        Hybrid chatbot: rule layer -> ML layer -> fallback.

        Returns dict with response, intent, confidence, method.
        """
        # Layer 1: Rule-based keyword matching
        matched_tag = self._chatbot_rule_match(message)
        if matched_tag and matched_tag in self._response_map:
            return {
                "response": random.choice(self._response_map[matched_tag]),
                "intent": matched_tag,
                "confidence": 1.0,
                "method": "rule",
            }

        # Layer 2: ML classifier
        cleaned = clean_text(message)
        X = self.chatbot_vectorizer.transform([cleaned])
        probabilities = self.chatbot_model.predict_proba(X)[0]
        predicted_idx = int(np.argmax(probabilities))
        predicted_tag = self.chatbot_model.classes_[predicted_idx]
        ml_confidence = float(probabilities[predicted_idx])

        # Layer 3: Confidence gate
        if ml_confidence >= CHATBOT_CONFIDENCE_THRESHOLD and predicted_tag in self._response_map:
            return {
                "response": random.choice(self._response_map[predicted_tag]),
                "intent": predicted_tag,
                "confidence": round(ml_confidence, 4),
                "method": "ml",
            }
        else:
            return {
                "response": CHATBOT_FALLBACK_RESPONSE,
                "intent": "fallback",
                "confidence": round(ml_confidence, 4),
                "method": "fallback",
            }

    # -------------------------------------------------------------------
    # Dashboard stats
    # -------------------------------------------------------------------

    def get_dashboard_stats(self) -> dict:
        """
        Aggregate statistics for the /dashboard/stats endpoint.

        Returns visit counts, unique customers, and sentiment breakdown.
        Sentiment breakdown comes from runtime sentiment_log if available,
        otherwise from the training-set class distribution (placeholder).
        """
        # Visit stats
        total_visits = len(self.visit_log)
        customer_ids = [v["customer_id"] for v in self.visit_log if v["customer_id"] != "new_visitor"]
        unique_customers = len(set(customer_ids))

        # Sentiment breakdown (from runtime log, or training-set fallback)
        if self.sentiment_log:
            sentiment_breakdown = {}
            for entry in self.sentiment_log:
                label = entry["label"]
                sentiment_breakdown[label] = sentiment_breakdown.get(label, 0) + 1
        else:
            # Training-set distribution as a placeholder
            sentiment_breakdown = {
                "Positive": 17261,
                "Negative": 4210,
                "Neutral": 1170,
                "_note": "Training-set distribution (no runtime calls logged yet)",
            }

        # Recent visits (last 20)
        recent_visits = self.visit_log[-20:] if self.visit_log else []

        return {
            "total_visits": total_visits,
            "unique_customers": unique_customers,
            "sentiment_breakdown": sentiment_breakdown,
            "recent_visits": recent_visits,
        }
