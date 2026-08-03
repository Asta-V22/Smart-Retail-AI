# Ethics: Consent, Privacy, and Bias in Facial Recognition for Retail

## Context

This project includes a face recognition module that identifies returning
customers by comparing live camera frames against a stored database of 128-d
facial embeddings. While this capability has clear business value (personalised
greetings, visit analytics, loyalty programmes), it raises significant ethical
concerns that any real deployment must address.

## Data Used in This Project

The face recognition module is developed and demonstrated using the **Labeled
Faces in the Wild (LFW)** dataset, a publicly available academic benchmark
consisting of celebrity photographs collected from news articles. LFW is used
here **strictly for development and evaluation purposes** — it is not customer
data, and no real retail customers were enrolled without consent.

For any self-collected test images used during development, only images of
consenting participants were used, and those images are not included in the
public repository.

## Consent

In a real retail deployment, facial recognition **must not be opt-out by
default**. Best practices include:

- **Explicit opt-in**: customers voluntarily register their face (e.g. via a
  loyalty app) rather than being silently enrolled from surveillance footage.
- **Clear signage**: physical signs at store entrances stating that facial
  recognition is in use, what data is collected, and how to opt out.
- **Easy withdrawal**: customers can request deletion of their facial encodings
  at any time (the system stores 128-d vectors, not actual photographs, making
  deletion straightforward).
- **Minors**: additional safeguards and parental consent required.

## Privacy

- **What is stored**: the system stores 128-d numerical vectors (embeddings),
  not raw photographs. These embeddings cannot be reverse-engineered into a
  recognisable face image, but they are still biometric data under most privacy
  regulations.
- **Applicable regulations**: GDPR (EU), CCPA/CPRA (California), India's DPDP
  Act 2023, and Illinois BIPA all classify facial embeddings as sensitive
  biometric data requiring heightened protection.
- **Data minimisation**: store only the embedding and a customer ID — no
  demographic inferences, no cross-store tracking, no sharing with third parties.
- **Retention limits**: delete embeddings after a defined period of inactivity
  (e.g. 12 months since last visit).

## Bias

Facial recognition systems exhibit well-documented accuracy disparities across
demographic groups:

- **Skin tone**: dlib's model (used here) was primarily trained on datasets
  with a skew towards lighter-skinned subjects. Recognition accuracy may be
  lower for darker-skinned individuals.
- **Gender**: false-positive rates tend to be higher for women in several
  commercial systems (NIST FRVT 2019).
- **Age**: very young and very old faces are underrepresented in training data.

Mitigation strategies for a production system:

1. **Benchmark on diverse test sets** (e.g. Balanced Faces in the Wild) before
   deployment, and report accuracy broken down by demographic group.
2. **Set a conservative threshold** (e.g. 0.5 instead of 0.6) to reduce false
   positives at the cost of more "new visitor" misclassifications.
3. **Human-in-the-loop**: for high-stakes decisions (e.g. loss prevention),
   never rely on automated facial recognition alone.
4. **Regular auditing**: monitor recognition accuracy over time, broken down by
   demographic group, and retrain or switch models if disparities emerge.

## Summary

Facial recognition in retail is a powerful but ethically sensitive technology.
This project demonstrates the technical capability using publicly available
benchmark data (LFW) while acknowledging that a real deployment requires
explicit consent, regulatory compliance, bias testing, and ongoing monitoring.
The design decisions made here (distance-threshold matching, embedding-only
storage, voluntary registration) are intentionally aligned with privacy-by-
design principles.
