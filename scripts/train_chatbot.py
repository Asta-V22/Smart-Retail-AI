"""
Train the chatbot's ML fallback classifier.

Takes the patterns from data/intents.json, applies text_utils.clean_text(),
vectorises with TF-IDF, and trains a Logistic Regression classifier.

Outputs:
  - app/models/chatbot_model.pkl
  - app/models/chatbot_vectorizer.pkl

The chatbot_service.py loads these at runtime for the ML layer.
"""

import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

from app.services.text_utils import clean_text

# ---- Paths ----------------------------------------------------------------
INTENTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "intents.json")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "app", "models")


# ---- 1. Load Intent Patterns ---------------------------------------------
print("=" * 60)
print("1. Loading intent patterns from intents.json")
print("=" * 60)

with open(INTENTS_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

texts = []
labels = []
for intent in data["intents"]:
    tag = intent["tag"]
    for pattern in intent["patterns"]:
        texts.append(clean_text(pattern))
        labels.append(tag)

print(f"Total training examples: {len(texts)}")
print(f"Number of intents: {len(data['intents'])}")
print(f"\nExamples per intent:")
for intent in data["intents"]:
    count = sum(1 for l in labels if l == intent["tag"])
    print(f"  {intent['tag']:25s}: {count} patterns")


# ---- 2. TF-IDF Vectorisation ---------------------------------------------
print("\n" + "=" * 60)
print("2. TF-IDF vectorisation")
print("=" * 60)

# For the chatbot, we use a smaller vocabulary since there are only ~200 patterns
vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2),
    sublinear_tf=True,
)

X = vectorizer.fit_transform(texts)
print(f"Feature matrix: {X.shape[0]} patterns x {X.shape[1]} features")


# ---- 3. Train Classifier -------------------------------------------------
print("\n" + "=" * 60)
print("3. Training Logistic Regression classifier")
print("=" * 60)

# With only ~200 examples and 20 classes, we use a simple model
# class_weight='balanced' ensures each intent is weighted equally
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
    solver="lbfgs",
    C=10.0,  # Slightly higher regularisation strength for small dataset
)
model.fit(X, labels)

# In-sample accuracy (since we're training on all data — no test split
# because we only have ~10 examples per class, not enough to split)
y_pred = model.predict(X)
print(f"\nTraining accuracy: {np.mean(np.array(y_pred) == np.array(labels)):.4f}")
print(f"\nClassification report (training set — for reference only):")
print(classification_report(labels, y_pred))


# ---- 4. Test Predictions --------------------------------------------------
print("=" * 60)
print("4. Test predictions on unseen phrasings")
print("=" * 60)

test_messages = [
    # Should match specific intents
    ("Hi, I need some help please", "greeting"),
    ("Where can I find my tracking info?", "order_tracking"),
    ("I'd like to send this back", "returns"),
    ("When are you guys open?", "store_hours"),
    ("Do you have a rewards card?", "loyalty_program"),
    ("This product is awful, I want my money back", "refund"),
    ("What sizes do you carry?", "sizing_help"),
    ("I need to talk to someone", "contact_support"),
    ("Got any deals right now?", "discount_codes"),
    ("How fast can you ship to California?", "delivery_time"),
]

print(f"\nTesting {len(test_messages)} messages:")
correct = 0
for msg, expected in test_messages:
    cleaned = clean_text(msg)
    X_test = vectorizer.transform([cleaned])
    probs = model.predict_proba(X_test)[0]
    pred_idx = int(np.argmax(probs))
    pred_tag = model.classes_[pred_idx]
    confidence = float(probs[pred_idx])

    match = "OK" if pred_tag == expected else "MISS"
    if pred_tag == expected:
        correct += 1
    print(f"  [{match}] '{msg[:50]}...' -> {pred_tag} (conf: {confidence:.3f}) [expected: {expected}]")

print(f"\n  Accuracy on test phrasings: {correct}/{len(test_messages)}")


# ---- 5. Export ------------------------------------------------------------
print("\n" + "=" * 60)
print("5. Exporting chatbot model + vectoriser")
print("=" * 60)

os.makedirs(MODELS_DIR, exist_ok=True)
model_path = os.path.join(MODELS_DIR, "chatbot_model.pkl")
vec_path = os.path.join(MODELS_DIR, "chatbot_vectorizer.pkl")

joblib.dump(model, model_path)
joblib.dump(vectorizer, vec_path)

print(f"  Model:      {model_path} ({os.path.getsize(model_path) / 1024:.1f} KB)")
print(f"  Vectoriser: {vec_path} ({os.path.getsize(vec_path) / 1024:.1f} KB)")

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
