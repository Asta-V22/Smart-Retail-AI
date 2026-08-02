"""
Chatbot service — hybrid rule-based + ML chatbot.

Architecture:
  1. Rule layer:  keyword / exact-phrase matching for high-confidence intents
                  (greetings, store hours, simple FAQs)
  2. ML fallback: TF-IDF + classifier trained on intents.json patterns
                  predicts intent → picks a random response from that intent
  3. Confidence gate: if ML confidence < 0.4, returns a "let me connect you
                  with a human" fallback instead of guessing

Stub — implementation in Phases 3–4.
"""
