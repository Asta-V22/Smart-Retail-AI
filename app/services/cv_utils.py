"""
OpenCV utility functions for image preprocessing (Module A1).

Provides reusable building blocks shared across the product classifier and
the face recognition pipeline.  Every function takes a numpy array (image)
and returns a numpy array, making them easy to compose into pipelines.

Design notes
------------
* **Haar cascades** are used for face *detection* (bounding boxes) because
  they're fast on CPUs and bundled with OpenCV — no extra download needed.
  The actual face *recognition* (identity matching) uses dlib's deep-learning
  128-d embeddings in a later module, so we deliberately keep detection simple
  and cheap here.
* **preprocess_for_mobilenet** resizes to 96×96 (not the default 224×224)
  to match the input shape we'll use for transfer learning.  MobileNetV2
  officially supports 96×96 as one of its valid input resolutions.  Smaller
  input → faster inference and a smaller model footprint, which matters for
  our free-tier deployment target.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Path to the Haar cascade XML bundled with OpenCV
# ---------------------------------------------------------------------------
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Load the cascade classifier once at module level (not per-call) so we don't
# re-parse the XML on every frame.
_face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert a BGR image to single-channel grayscale.

    Why grayscale?  Haar cascades operate on intensity differences (bright vs.
    dark regions), so colour information isn't needed and removing it makes
    processing ~3× faster.

    Parameters
    ----------
    image : np.ndarray
        BGR image (H, W, 3) as loaded by ``cv2.imread()``.

    Returns
    -------
    np.ndarray
        Grayscale image (H, W).
    """
    if len(image.shape) == 2:
        # Already grayscale
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_image(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """
    Resize an image to exact ``(width, height)`` dimensions.

    Uses ``cv2.INTER_AREA`` when shrinking (avoids aliasing) and
    ``cv2.INTER_LINEAR`` when enlarging (smooth interpolation).

    Parameters
    ----------
    image : np.ndarray
        Input image (any number of channels).
    target_size : tuple[int, int]
        ``(width, height)`` — note OpenCV convention (width first).

    Returns
    -------
    np.ndarray
        Resized image.
    """
    h, w = image.shape[:2]
    target_w, target_h = target_size

    # Pick the interpolation method based on whether we're shrinking or growing
    interp = cv2.INTER_AREA if (target_w * target_h) < (w * h) else cv2.INTER_LINEAR
    return cv2.resize(image, (target_w, target_h), interpolation=interp)


def apply_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Apply Gaussian blur for noise reduction.

    Gaussian blur smooths out high-frequency noise while preserving edges
    better than a simple box blur.  A 5×5 kernel is the standard starting
    point — small enough to keep useful detail, large enough to suppress
    sensor noise.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    kernel_size : int
        Must be odd and positive (default 5).

    Returns
    -------
    np.ndarray
        Blurred image.
    """
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def detect_edges(image: np.ndarray, low_thresh: int = 50, high_thresh: int = 150) -> np.ndarray:
    """
    Canny edge detection.

    Canny finds edges by looking for intensity gradients — a pixel is
    classified as an edge if its gradient magnitude exceeds ``high_thresh``,
    and weak edges (between ``low_thresh`` and ``high_thresh``) are kept only
    if they're connected to a strong edge.  The recommended ratio of
    low:high is roughly 1:3.

    Parameters
    ----------
    image : np.ndarray
        Grayscale image (single channel).
    low_thresh : int
        Lower hysteresis threshold.
    high_thresh : int
        Upper hysteresis threshold.

    Returns
    -------
    np.ndarray
        Binary edge map (0 or 255).
    """
    if len(image.shape) == 3:
        image = to_grayscale(image)
    return cv2.Canny(image, low_thresh, high_thresh)


def detect_faces_haar(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Detect faces using the Haar cascade classifier.

    How the cascade works (interview talking-point):
      1. Compute an **integral image** so any rectangle sum is O(1).
      2. Slide a window across the image at multiple scales.
      3. At each position, run a *cascade* of increasingly complex stages.
         Stage 1 uses just ~2 Haar features and rejects ~50 % of windows
         instantly.  Only survivors advance to the next stage.
      4. A window that passes all stages is declared a face detection.

    Parameters
    ----------
    image : np.ndarray
        BGR or grayscale image.

    Returns
    -------
    list[tuple[int, int, int, int]]
        List of ``(x, y, w, h)`` bounding boxes for each detected face.
    """
    gray = to_grayscale(image) if len(image.shape) == 3 else image

    # scaleFactor=1.1  → 10 % size reduction per scan pass (finer = slower but
    #                     catches smaller faces)
    # minNeighbors=5   → a detection must be confirmed by at least 5 overlapping
    #                     rectangles to be kept (reduces false positives)
    # minSize=(30, 30) → ignore detections smaller than 30×30 px
    detections = _face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    if len(detections) == 0:
        return []

    # Convert from numpy array to list of tuples for cleaner downstream use
    return [tuple(int(v) for v in box) for box in detections]


def preprocess_for_mobilenet(image: np.ndarray) -> np.ndarray:
    """
    Prepare an image for MobileNetV2 inference.

    Steps:
      1. Resize to 96×96 (the input resolution we chose for transfer learning).
      2. Convert BGR→RGB (OpenCV loads BGR; TF/Keras expects RGB).
      3. Cast to float32 and normalize pixel values from [0, 255] to [-1, 1]
         using ``tf.keras.applications.mobilenet_v2.preprocess_input`` logic
         (which is simply ``(pixel / 127.5) - 1``).
      4. Add a batch dimension so the shape is ``(1, 96, 96, 3)`` — ready to
         pass directly to ``model.predict()``.

    Parameters
    ----------
    image : np.ndarray
        BGR image as loaded by ``cv2.imread()``.

    Returns
    -------
    np.ndarray
        Float32 array of shape ``(1, 96, 96, 3)`` with values in [-1, 1].
    """
    # 1. Resize to 96×96
    resized = resize_image(image, (96, 96))

    # 2. BGR → RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # 3. Normalize to [-1, 1]  (MobileNetV2 preprocess_input formula)
    normalized = (rgb.astype(np.float32) / 127.5) - 1.0

    # 4. Add batch dimension
    return np.expand_dims(normalized, axis=0)


def draw_face_boxes(image: np.ndarray, boxes: list[tuple[int, int, int, int]],
                    color: tuple[int, int, int] = (0, 255, 0),
                    thickness: int = 2) -> np.ndarray:
    """
    Draw rectangles on an image for each detected face.

    This is a visualisation helper — not used in the inference pipeline itself,
    but useful for debugging and for the checkpoint demo.

    Parameters
    ----------
    image : np.ndarray
        BGR image to draw on (will be modified **in place**).
    boxes : list[tuple[int, int, int, int]]
        ``(x, y, w, h)`` bounding boxes from ``detect_faces_haar()``.
    color : tuple[int, int, int]
        BGR colour for the rectangle (default: green).
    thickness : int
        Line thickness in pixels.

    Returns
    -------
    np.ndarray
        The same image with rectangles drawn.
    """
    output = image.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(output, (x, y), (x + w, y + h), color, thickness)
    return output
