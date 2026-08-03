"""
03 -- Sentiment Model Training (TF-IDF + Logistic Regression / SVM)
====================================================================
Trains a sentiment classifier on the Women's E-Commerce Clothing Reviews
dataset using the bucketing rule from Phase 1:

  Positive: Rating >= 4 AND Recommended IND == 1
  Negative: Rating <= 2 OR  Recommended IND == 0
  Neutral:  everything else

Approach:
  1. Load reviews, apply bucketing, clean text with text_utils.py
  2. TF-IDF vectorisation (max 5,000 features, unigrams + bigrams)
  3. Train both Logistic Regression and SVM with class_weight='balanced'
  4. Compare on held-out test set
  5. Export the better model + vectoriser via joblib

Why class_weight='balanced':
  With Positive=76%, Negative=19%, Neutral=5%, an unweighted model could
  hit 76% accuracy by always predicting Positive.  'balanced' makes each
  class's weight inversely proportional to its frequency, forcing the
  model to pay attention to Neutral and Negative too.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import csv
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, confusion_matrix
import joblib

from app.services.text_utils import clean_text

# ---- Configuration --------------------------------------------------------
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)   # Unigrams + bigrams
TEST_SIZE = 0.2
RANDOM_STATE = 42

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "reviews.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "app", "models")
LABELS = ["Negative", "Neutral", "Positive"]


# ---- 1. Load & Label Data -------------------------------------------------
print("=" * 60)
print("1. Loading and labelling reviews")
print("=" * 60)

reviews = []
with open(DATA_PATH, "r", encoding="utf-8", errors="replace") as f:
    reader = csv.DictReader(f)
    for row in reader:
        text = row.get("Review Text", "").strip()
        if not text:
            continue

        rating = int(row["Rating"])
        recommended = int(row["Recommended IND"])

        # Bucketing rule from Phase 1 EDA
        if rating >= 4 and recommended == 1:
            sentiment = "Positive"
        elif rating <= 2 or recommended == 0:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"

        reviews.append({"text": text, "sentiment": sentiment})

print(f"Total labelled reviews: {len(reviews)}")
for label in LABELS:
    count = sum(1 for r in reviews if r["sentiment"] == label)
    print(f"  {label}: {count} ({count/len(reviews)*100:.1f}%)")


# ---- 2. Clean Text --------------------------------------------------------
print("\n" + "=" * 60)
print("2. Cleaning text with text_utils.py")
print("=" * 60)

texts = [clean_text(r["text"]) for r in reviews]
labels_arr = [r["sentiment"] for r in reviews]

# Show a few examples
for i in range(3):
    print(f"\n  Raw:     {reviews[i]['text'][:80]}...")
    print(f"  Cleaned: {texts[i][:80]}...")
    print(f"  Label:   {labels_arr[i]}")


# ---- 3. TF-IDF Vectorisation ----------------------------------------------
print("\n" + "=" * 60)
print(f"3. TF-IDF vectorisation (max {MAX_FEATURES} features, ngram={NGRAM_RANGE})")
print("=" * 60)

vectorizer = TfidfVectorizer(
    max_features=MAX_FEATURES,
    ngram_range=NGRAM_RANGE,
    sublinear_tf=True,  # Apply log normalisation to TF (reduces effect of very frequent terms)
)

X = vectorizer.fit_transform(texts)
print(f"Feature matrix: {X.shape[0]} documents x {X.shape[1]} features")
print(f"Non-zero entries: {X.nnz} ({X.nnz / (X.shape[0] * X.shape[1]) * 100:.2f}% dense)")

# Show top features by IDF
feature_names = vectorizer.get_feature_names_out()
idf_scores = vectorizer.idf_
top_idf_idx = np.argsort(idf_scores)[-10:][::-1]
print(f"\nTop 10 highest-IDF features (rarest, most discriminative):")
for idx in top_idf_idx:
    print(f"  {feature_names[idx]:25s}  IDF={idf_scores[idx]:.3f}")


# ---- 4. Train/Test Split --------------------------------------------------
print("\n" + "=" * 60)
print(f"4. Train/test split ({int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)})")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, labels_arr, test_size=TEST_SIZE,
    random_state=RANDOM_STATE, stratify=labels_arr,
)

print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
for label in LABELS:
    train_count = sum(1 for y in y_train if y == label)
    test_count = sum(1 for y in y_test if y == label)
    print(f"  {label}: train={train_count}, test={test_count}")


# ---- 5. Train Models ------------------------------------------------------
print("\n" + "=" * 60)
print("5. Training Logistic Regression + SVM (both with class_weight='balanced')")
print("=" * 60)

# Logistic Regression
print("\n--- Logistic Regression ---")
lr = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=RANDOM_STATE,
    solver="lbfgs",
)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

print(classification_report(y_test, lr_pred, target_names=LABELS))
print("Confusion Matrix:")
lr_cm = confusion_matrix(y_test, lr_pred, labels=LABELS)
print(f"{'':>12s}  {'Neg':>8s}  {'Neu':>8s}  {'Pos':>8s}")
for i, label in enumerate(LABELS):
    print(f"{label:>12s}  {lr_cm[i][0]:8d}  {lr_cm[i][1]:8d}  {lr_cm[i][2]:8d}")

# SVM (LinearSVC wrapped in CalibratedClassifierCV for predict_proba support)
print("\n--- SVM (LinearSVC + Calibration) ---")
base_svm = LinearSVC(
    class_weight="balanced",
    max_iter=5000,
    random_state=RANDOM_STATE,
)
# CalibratedClassifierCV wraps the SVM to provide probability estimates
# via Platt scaling — needed so analyze_sentiment() can return confidence
svm = CalibratedClassifierCV(base_svm, cv=3)
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)

print(classification_report(y_test, svm_pred, target_names=LABELS))
print("Confusion Matrix:")
svm_cm = confusion_matrix(y_test, svm_pred, labels=LABELS)
print(f"{'':>12s}  {'Neg':>8s}  {'Neu':>8s}  {'Pos':>8s}")
for i, label in enumerate(LABELS):
    print(f"{label:>12s}  {svm_cm[i][0]:8d}  {svm_cm[i][1]:8d}  {svm_cm[i][2]:8d}")


# ---- 6. Compare & Select Best ---------------------------------------------
print("\n" + "=" * 60)
print("6. Comparing models")
print("=" * 60)

from sklearn.metrics import f1_score

lr_f1 = f1_score(y_test, lr_pred, average="macro")
svm_f1 = f1_score(y_test, svm_pred, average="macro")

print(f"  Logistic Regression macro-F1: {lr_f1:.4f}")
print(f"  SVM (calibrated)    macro-F1: {svm_f1:.4f}")

if lr_f1 >= svm_f1:
    best_model = lr
    best_name = "Logistic Regression"
else:
    best_model = svm
    best_name = "SVM (calibrated)"

print(f"\n  Winner: {best_name}")


# ---- 7. Export -------------------------------------------------------------
print("\n" + "=" * 60)
print("7. Exporting model + vectoriser")
print("=" * 60)

os.makedirs(MODELS_DIR, exist_ok=True)
model_path = os.path.join(MODELS_DIR, "sentiment_model.pkl")
vec_path = os.path.join(MODELS_DIR, "vectorizer.pkl")

joblib.dump(best_model, model_path)
joblib.dump(vectorizer, vec_path)

print(f"  Model:      {model_path} ({os.path.getsize(model_path) / 1024:.1f} KB)")
print(f"  Vectoriser: {vec_path} ({os.path.getsize(vec_path) / 1024:.1f} KB)")

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
