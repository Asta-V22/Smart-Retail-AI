"""
02 -- Face Recognition Setup (dlib 128-d Embeddings)
=====================================================
Demonstrates:
  1. How face recognition works (128-d embeddings from dlib's ResNet)
  2. Building a face database from LFW (Labeled Faces in the Wild)
  3. Distance-threshold matching (why 0.6 is the standard cutoff)
  4. Testing same-person matching vs unknown-person rejection

How the 128-d embedding works (interview talking-point):
  - dlib's ResNet was trained on ~3M face images with TRIPLET LOSS
  - Triplet loss: given (anchor, positive, negative), learn to make
    distance(anchor, positive) < distance(anchor, negative) by a margin
  - Result: faces of the SAME person cluster close together in 128-d space,
    faces of DIFFERENT people are far apart
  - At inference: compute Euclidean distance between embeddings
  - Threshold 0.6: empirically tuned, achieves 99.38% on LFW benchmark
  - Lower threshold = stricter (fewer false positives, more false negatives)

Ethics note (AGENTS.md S10):
  LFW is used here for DEVELOPMENT AND DEMO ONLY. In a real retail
  deployment, facial recognition requires explicit customer consent,
  clear signage, opt-out mechanisms, and compliance with local privacy
  laws (GDPR, CCPA, etc.). See the ethics section in the project report.
"""

import os
import sys
import numpy as np
import pickle

# ---- Configuration --------------------------------------------------------
# How many people to include (minimum images per person in LFW)
MIN_FACES_PER_PERSON = 30   # Gives ~13-15 people with enough samples
NUM_PEOPLE_TO_REGISTER = 10 # Register first 10, keep rest for testing
RECOGNITION_THRESHOLD = 0.6

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..")
FACE_DB_PATH = os.path.join(PROJECT_ROOT, "app", "models", "face_db.pkl")

# Add project root to path for imports
sys.path.insert(0, PROJECT_ROOT)


# ---- 1. Load LFW Dataset --------------------------------------------------
print("=" * 60)
print("1. Loading LFW (Labeled Faces in the Wild)")
print("=" * 60)

from sklearn.datasets import fetch_lfw_people

# Fetch color images at 50% resolution (125x94 pixels)
# This is enough for dlib's face detector to work
print("Downloading LFW dataset (may take a minute on first run)...")
lfw = fetch_lfw_people(
    min_faces_per_person=MIN_FACES_PER_PERSON,
    resize=0.5,
    color=True,
)

print(f"Total images: {len(lfw.images)}")
print(f"Image shape: {lfw.images[0].shape}")
print(f"Pixel range: [{lfw.images[0].min():.1f}, {lfw.images[0].max():.1f}]")
print(f"\nPeople ({len(lfw.target_names)} total):")
for i, name in enumerate(lfw.target_names):
    count = int(np.sum(lfw.target == i))
    print(f"  {name}: {count} images")


# ---- 2. Generate 128-d Face Encodings --------------------------------------
print("\n" + "=" * 60)
print("2. Generating 128-d face encodings")
print("=" * 60)

import face_recognition

# LFW images from sklearn are float [0, 1] — face_recognition needs uint8 [0, 255]
def lfw_to_uint8(img):
    """Convert sklearn LFW image (float 0-1) to uint8 0-255 for face_recognition."""
    return (img * 255).astype(np.uint8)


# Register first N people (1 encoding per person from their first image)
face_db = {"encodings": [], "names": []}
registered_people = []

for person_idx in range(min(NUM_PEOPLE_TO_REGISTER, len(lfw.target_names))):
    person_name = lfw.target_names[person_idx]
    person_mask = lfw.target == person_idx
    person_images = lfw.images[person_mask]

    # Use the first image for registration
    img_uint8 = lfw_to_uint8(person_images[0])

    # face_recognition expects RGB (LFW from sklearn is already RGB)
    encodings = face_recognition.face_encodings(img_uint8)

    if encodings:
        face_db["encodings"].append(encodings[0])
        face_db["names"].append(person_name)
        registered_people.append(person_name)
        print(f"  Registered: {person_name} (encoding shape: {encodings[0].shape})")
    else:
        # If face detection fails at this resolution, try upscaling
        import cv2
        upscaled = cv2.resize(img_uint8, (img_uint8.shape[1]*3, img_uint8.shape[0]*3),
                              interpolation=cv2.INTER_LINEAR)
        encodings = face_recognition.face_encodings(upscaled)
        if encodings:
            face_db["encodings"].append(encodings[0])
            face_db["names"].append(person_name)
            registered_people.append(person_name)
            print(f"  Registered: {person_name} (upscaled, encoding shape: {encodings[0].shape})")
        else:
            print(f"  SKIPPED: {person_name} (no face detected even after upscaling)")

print(f"\nRegistered {len(face_db['encodings'])} people in face database.")


# ---- 3. Distance-Threshold Logic -------------------------------------------
print("\n" + "=" * 60)
print("3. Distance-threshold visualization")
print("=" * 60)

if len(face_db["encodings"]) >= 2:
    # Compute pairwise distances between all registered people
    n = len(face_db["encodings"])
    print(f"\nPairwise Euclidean distances between {n} registered people:")
    print(f"  (Same person should be < {RECOGNITION_THRESHOLD}, different > {RECOGNITION_THRESHOLD})")
    print()

    # Header
    header = "              " + "  ".join(f"{name[:10]:>10s}" for name in face_db["names"])
    print(header)

    for i in range(n):
        row = f"{face_db['names'][i]:>13s} "
        for j in range(n):
            dist = float(np.linalg.norm(
                face_db["encodings"][i] - face_db["encodings"][j]
            ))
            marker = " " if i == j else ("*" if dist < RECOGNITION_THRESHOLD else " ")
            row += f"  {dist:9.4f}{marker}"
        print(row)

    print(f"\n  * = would match (distance < {RECOGNITION_THRESHOLD})")
    print(f"  Diagonal = 0.0000 (same encoding compared to itself)")
    print(f"\n  Key insight: ALL off-diagonal distances should be > {RECOGNITION_THRESHOLD}")
    print(f"  since these are DIFFERENT people. If any are below, the threshold")
    print(f"  needs tightening or the images are too similar.")


# ---- 4. Test: Same Person (Should Match) -----------------------------------
print("\n" + "=" * 60)
print("4. Test: Same person match (second image of first registered person)")
print("=" * 60)

if registered_people:
    test_person_name = registered_people[0]
    test_person_idx = list(lfw.target_names).index(test_person_name)
    test_person_images = lfw.images[lfw.target == test_person_idx]

    if len(test_person_images) > 1:
        # Use the SECOND image (different photo, same person)
        test_img = lfw_to_uint8(test_person_images[1])
        test_encodings = face_recognition.face_encodings(test_img)

        if not test_encodings:
            # Try upscaling
            import cv2
            test_img_up = cv2.resize(test_img, (test_img.shape[1]*3, test_img.shape[0]*3))
            test_encodings = face_recognition.face_encodings(test_img_up)

        if test_encodings:
            distances = face_recognition.face_distance(
                face_db["encodings"], test_encodings[0]
            )
            best_idx = int(np.argmin(distances))
            best_distance = float(distances[best_idx])
            best_name = face_db["names"][best_idx]

            print(f"  Test image: second photo of '{test_person_name}'")
            print(f"  Best match: '{best_name}' (distance: {best_distance:.4f})")
            print(f"  Threshold: {RECOGNITION_THRESHOLD}")
            print(f"  Result: {'MATCH' if best_distance < RECOGNITION_THRESHOLD else 'NO MATCH'}")

            if best_name == test_person_name and best_distance < RECOGNITION_THRESHOLD:
                print(f"  [OK] Correctly identified same person!")
            else:
                print(f"  [WARN] Unexpected result — check threshold or image quality")

            # Show all distances
            print(f"\n  Distances to all registered people:")
            for i, (name, dist) in enumerate(zip(face_db["names"], distances)):
                match_str = " <-- MATCH" if dist < RECOGNITION_THRESHOLD else ""
                print(f"    {name}: {dist:.4f}{match_str}")
        else:
            print(f"  [SKIP] Could not detect face in test image")
    else:
        print(f"  [SKIP] Only 1 image available for {test_person_name}")


# ---- 5. Test: Unknown Person (Should NOT Match) ----------------------------
print("\n" + "=" * 60)
print("5. Test: Unknown person (should return 'new_visitor')")
print("=" * 60)

# Use a person who was NOT registered (one of the people we skipped)
unregistered_idx = None
for idx in range(len(lfw.target_names)):
    if lfw.target_names[idx] not in registered_people:
        unregistered_idx = idx
        break

if unregistered_idx is not None:
    unknown_name = lfw.target_names[unregistered_idx]
    unknown_images = lfw.images[lfw.target == unregistered_idx]
    unknown_img = lfw_to_uint8(unknown_images[0])

    unknown_encodings = face_recognition.face_encodings(unknown_img)
    if not unknown_encodings:
        import cv2
        unknown_img_up = cv2.resize(unknown_img, (unknown_img.shape[1]*3, unknown_img.shape[0]*3))
        unknown_encodings = face_recognition.face_encodings(unknown_img_up)

    if unknown_encodings:
        distances = face_recognition.face_distance(
            face_db["encodings"], unknown_encodings[0]
        )
        best_idx = int(np.argmin(distances))
        best_distance = float(distances[best_idx])

        print(f"  Test image: '{unknown_name}' (NOT in database)")
        print(f"  Closest match: '{face_db['names'][best_idx]}' (distance: {best_distance:.4f})")
        print(f"  Threshold: {RECOGNITION_THRESHOLD}")
        print(f"  Result: {'REJECTED (new_visitor)' if best_distance >= RECOGNITION_THRESHOLD else 'FALSE MATCH!'}")

        if best_distance >= RECOGNITION_THRESHOLD:
            print(f"  [OK] Correctly rejected unknown person!")
        else:
            print(f"  [WARN] False positive! Distance {best_distance:.4f} < threshold {RECOGNITION_THRESHOLD}")
    else:
        print(f"  [SKIP] Could not detect face in unknown person's image")
else:
    print(f"  [SKIP] All LFW people were registered, no unknown person to test")


# ---- 6. Save Face Database -------------------------------------------------
print("\n" + "=" * 60)
print("6. Saving face database")
print("=" * 60)

os.makedirs(os.path.dirname(FACE_DB_PATH), exist_ok=True)
with open(FACE_DB_PATH, "wb") as f:
    pickle.dump(face_db, f)

print(f"Face database saved to: {FACE_DB_PATH}")
print(f"  {len(face_db['encodings'])} people registered")
print(f"  Each encoding: {face_db['encodings'][0].shape if face_db['encodings'] else 'N/A'}")

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
