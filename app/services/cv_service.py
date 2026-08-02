"""
Computer vision service — product classification and face recognition.

Wraps the trained models and provides high-level functions:
  - classify_product(image_bytes) → (category, confidence)
  - register_face(image_bytes, customer_name) → stored encoding
  - recognize_face(image_bytes) → customer_id or "new_visitor"
  - get_visit_log() → list of visit records

Stub — implementation in Phases 2–4.
"""
