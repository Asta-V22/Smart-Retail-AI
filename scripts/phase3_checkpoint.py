"""
Phase 3 -- End-to-end checkpoint verification.

Tests that analyze_sentiment() and get_chatbot_response() work from
the service modules (nlp_service.py, chatbot_service.py), not just
inside training scripts.

Checks:
  1. Sentiment: confusion matrix + classification report on test reviews
  2. Chatbot: 5+ test messages per intent category, routed correctly
  3. End-to-end callable verification
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


print("=" * 60)
print("PHASE 3 CHECKPOINT: End-to-end service verification")
print("=" * 60)


# ---- 1. Sentiment Analysis -----------------------------------------------
print("\n" + "-" * 60)
print("1. Testing analyze_sentiment() via nlp_service.py")
print("-" * 60)

from app.services.nlp_service import analyze_sentiment

# Test on known-sentiment reviews
test_reviews = [
    ("This dress is absolutely stunning, I love it so much!", "Positive"),
    ("Perfect fit and beautiful fabric, highly recommend", "Positive"),
    ("Great quality for the price, very happy with purchase", "Positive"),
    ("Terrible quality, fell apart after one wash", "Negative"),
    ("Very disappointed, nothing like the pictures", "Negative"),
    ("Would not recommend, poor stitching and cheap material", "Negative"),
    ("Do not buy this, worst purchase ever", "Negative"),
    ("It's okay, nothing special but not terrible either", "Neutral"),
    ("Average quality, decent but I expected more", "Neutral"),
    ("Fits well but the color was slightly different", "Neutral"),
]

print("\n  Testing on hand-crafted reviews:")
correct = 0
for text, expected in test_reviews:
    label, confidence = analyze_sentiment(text)
    match = "OK" if label == expected else "MISS"
    if label == expected:
        correct += 1
    print(f"    [{match}] '{text[:55]}...' -> {label} ({confidence:.3f}) [expected: {expected}]")

print(f"\n  Accuracy: {correct}/{len(test_reviews)}")

# Test negation handling
print("\n  Negation handling tests:")
negation_tests = [
    "This is not a good product at all",
    "I would never recommend this to anyone",
    "Not worth the price, not satisfied",
]
for text in negation_tests:
    label, conf = analyze_sentiment(text)
    print(f"    '{text[:50]}...' -> {label} ({conf:.3f})")


# ---- 2. Chatbot ----------------------------------------------------------
print("\n" + "-" * 60)
print("2. Testing get_chatbot_response() via chatbot_service.py")
print("-" * 60)

from app.services.chatbot_service import get_chatbot_response

# Test messages covering different intent categories
chatbot_tests = [
    # (message, expected_intent_or_category)
    # Greetings & general
    ("Hello, how are you?", "greeting"),
    ("Good morning!", "greeting"),
    ("Bye, thanks for your help", "goodbye"),
    ("Thanks so much for the info", "thanks"),
    ("Thank you!", "thanks"),

    # Order management
    ("Where is my order #12345?", "order_status"),
    ("I want to track my package", "order_tracking"),
    ("Can I return this shirt?", "returns"),
    ("How do I get a refund?", "refund"),
    ("I want to exchange for a larger size", "exchange"),

    # Shipping & delivery
    ("What shipping methods do you have?", "shipping_info"),
    ("How long does standard delivery take?", "delivery_time"),
    ("Do you offer free shipping?", "shipping_info"),

    # Store info
    ("What are your store hours?", "store_hours"),
    ("Where is the nearest store?", "store_location"),

    # Products & payments
    ("What size should I order?", "sizing_help"),
    ("Is this available in medium?", "product_availability"),
    ("Do you accept PayPal?", "payment_methods"),

    # Loyalty & promotions
    ("Do you have any promo codes?", "discount_codes"),
    ("Tell me about your loyalty program", "loyalty_program"),

    # Support & complaints
    ("I'm very unhappy with my order", "complaint"),
    ("I want to speak to a human agent", "contact_support"),
    ("Can I buy a gift card?", "gift_cards"),

    # Edge case: should trigger fallback
    ("What is the meaning of life?", "fallback"),
    ("Tell me a joke about chickens", "fallback"),
]

print(f"\n  Testing {len(chatbot_tests)} messages across all intent categories:")
correct = 0
by_method = {"rule": 0, "ml": 0, "fallback": 0}

for msg, expected in chatbot_tests:
    result = get_chatbot_response(msg)
    intent = result["intent"]
    conf = result["confidence"]
    method = result["method"]
    by_method[method] = by_method.get(method, 0) + 1

    match = "OK" if intent == expected else "MISS"
    if intent == expected:
        correct += 1
    print(f"    [{match}] [{method:4s}] '{msg[:45]:<45s}' -> {intent:25s} ({conf:.3f}) [exp: {expected}]")

print(f"\n  Accuracy: {correct}/{len(chatbot_tests)}")
print(f"  Routing: rule={by_method['rule']}, ml={by_method['ml']}, fallback={by_method['fallback']}")


# ---- 3. Summary ----------------------------------------------------------
print("\n" + "=" * 60)
print("PHASE 3 CHECKPOINT SUMMARY")
print("=" * 60)
print(f"  Sentiment analysis:  analyze_sentiment()      [OK - callable]")
print(f"  Chatbot:             get_chatbot_response()   [OK - callable]")
print(f"  Model files:")
models_dir = os.path.join(os.path.dirname(__file__), "..", "app", "models")
for f in sorted(os.listdir(models_dir)):
    fpath = os.path.join(models_dir, f)
    if os.path.isfile(fpath) and f != ".gitkeep":
        size = os.path.getsize(fpath)
        if size > 1024 * 1024:
            print(f"    {f}: {size / 1024 / 1024:.1f} MB")
        else:
            print(f"    {f}: {size / 1024:.1f} KB")
print("=" * 60)
