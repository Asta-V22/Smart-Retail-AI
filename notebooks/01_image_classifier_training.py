"""
01 -- Image Classifier Training (MobileNetV2 Transfer Learning)
================================================================
Colab-ready script.  Upload to Google Colab (GPU runtime) or run locally
on CPU — the frozen-base config with 2000 images at 96x96 is lightweight
enough for CPU training in a few minutes.

Transfer learning approach (interview talking-point):
  1. Load MobileNetV2 pretrained on 1.4M ImageNet images
  2. FREEZE the entire base (no gradient updates through 2.2M params)
  3. Add a custom head: GlobalAveragePooling2D -> Dropout(0.3) -> Dense(5)
  4. Train only the head (~6K params) for 5-8 epochs
  5. Export product_classifier.h5

Why GlobalAveragePooling instead of Flatten:
  - Flatten(3x3x1280) = 11,520-d vector -> massive Dense layer, overfitting
  - GAP averages each channel spatially -> compact 1280-d vector
  - Also provides spatial invariance (WHERE a feature appears doesn't matter)

Why 96x96 instead of 224x224:
  - MobileNetV2 officially supports 96x96 as a valid input resolution
  - Smaller input -> faster inference, smaller model, friendlier for free-tier deploy
  - Accuracy trade-off is acceptable for a 5-class clothing problem
"""

import os
import numpy as np
import cv2

# ---- Configuration --------------------------------------------------------
IMG_SIZE = 96
NUM_CLASSES = 5
EPOCHS = 8
BATCH_SIZE = 32
RANDOM_STATE = 42

# The 5 Fashion-MNIST classes we selected in Phase 1
CLASS_NAMES = ["T-shirt/top", "Trouser", "Dress", "Sneaker", "Bag"]
# Original Fashion-MNIST class indices that map to our 0-4
ORIGINAL_CLASS_IDS = [0, 1, 3, 7, 8]

# Paths — adjust if running in Colab (upload the .npz first)
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "fashion_mnist_5class.npz")
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "models", "product_classifier.h5")


# ---- 1. Load & Prepare Data -----------------------------------------------
print("=" * 60)
print("1. Loading Fashion-MNIST 5-class subset")
print("=" * 60)

data = np.load(DATA_PATH)
images = data["images"]   # (2000, 28, 28) uint8 grayscale
labels = data["labels"]   # (2000,) original Fashion-MNIST class indices

print(f"Loaded: {len(images)} images, shape {images[0].shape}")

# Remap labels from original Fashion-MNIST indices (0,1,3,7,8) to (0,1,2,3,4)
label_map = {orig: new for new, orig in enumerate(ORIGINAL_CLASS_IDS)}
labels = np.array([label_map[l] for l in labels])

# Convert 28x28 grayscale -> 96x96 RGB (MobileNetV2 expects 3 channels)
print("Resizing 28x28 grayscale -> 96x96 RGB...")
images_rgb = []
for img in images:
    # Grayscale to RGB (stack 3 copies)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    # Resize to 96x96
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    images_rgb.append(resized)
images_rgb = np.array(images_rgb, dtype=np.float32)

# Normalize to [-1, 1] — MobileNetV2's expected input range
# Formula: (pixel / 127.5) - 1.0
images_norm = (images_rgb / 127.5) - 1.0
print(f"Preprocessed shape: {images_norm.shape}, range: [{images_norm.min():.1f}, {images_norm.max():.1f}]")


# ---- 2. Train / Val / Test Split ------------------------------------------
print("\n" + "=" * 60)
print("2. Splitting data (70% train / 15% val / 15% test)")
print("=" * 60)

from sklearn.model_selection import train_test_split

# First split: 85% temp, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(
    images_norm, labels, test_size=0.15, random_state=RANDOM_STATE, stratify=labels
)
# Second split: ~82.4% train, ~17.6% val (of the 85% temp = 15% of total)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=RANDOM_STATE, stratify=y_temp
)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
for name, y in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    counts = [int(np.sum(y == i)) for i in range(NUM_CLASSES)]
    print(f"  {name}: {dict(zip(CLASS_NAMES, counts))}")


# ---- 3. Build Model -------------------------------------------------------
print("\n" + "=" * 60)
print("3. Building MobileNetV2 with frozen base + custom head")
print("=" * 60)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Load MobileNetV2 pretrained on ImageNet, without the top classification layer
base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,       # Remove ImageNet's 1000-class Dense layer
    weights="imagenet",      # Use pretrained weights
)

# FREEZE the entire base — no gradient updates
# With only 2000 images, unfreezing would risk overfitting the 2.2M base params
base_model.trainable = False

# Build the full model: frozen base -> custom head
model = keras.Sequential([
    base_model,
    # GlobalAveragePooling: (batch, 3, 3, 1280) -> (batch, 1280)
    # Much more compact than Flatten (which would give 11520-d)
    layers.GlobalAveragePooling2D(),
    # Dropout for regularization — randomly zeros 30% of activations during training
    layers.Dropout(0.3),
    # Final classification layer — 5 classes with softmax probabilities
    layers.Dense(NUM_CLASSES, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# Show model summary — note how few trainable params there are
model.summary()
trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
total = sum(int(np.prod(w.shape)) for w in model.weights)
print(f"\nTrainable params: {trainable:,} / {total:,} total ({trainable/total*100:.2f}%)")


# ---- 4. Train -------------------------------------------------------------
print("\n" + "=" * 60)
print(f"4. Training for up to {EPOCHS} epochs (early stopping on val_accuracy)")
print("=" * 60)

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=3,                # Stop if val_accuracy doesn't improve for 3 epochs
    restore_best_weights=True, # Roll back to the best epoch's weights
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1,
)


# ---- 5. Evaluate ----------------------------------------------------------
print("\n" + "=" * 60)
print("5. Evaluation (on held-out validation and test sets)")
print("=" * 60)

val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Validation Accuracy: {val_acc:.4f}")
print(f"Test Accuracy:       {test_acc:.4f}")

# Confusion matrix on test set
from sklearn.metrics import confusion_matrix, classification_report

y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
cm = confusion_matrix(y_test, y_pred)

print(f"\nConfusion Matrix (rows=actual, cols=predicted):")
# Print header
header = "          " + "  ".join(f"{n[:7]:>7s}" for n in CLASS_NAMES)
print(header)
for i, row in enumerate(cm):
    row_str = "  ".join(f"{v:7d}" for v in row)
    print(f"{CLASS_NAMES[i]:>9s} {row_str}")

print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))


# ---- 6. Save Model --------------------------------------------------------
print("=" * 60)
print("6. Saving model")
print("=" * 60)

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
model.save(MODEL_SAVE_PATH)
print(f"Model saved to: {MODEL_SAVE_PATH}")
print(f"File size: {os.path.getsize(MODEL_SAVE_PATH) / 1024 / 1024:.1f} MB")
