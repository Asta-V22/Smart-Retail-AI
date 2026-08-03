"""
Chatbot router — hybrid rule-based + ML chatbot endpoint.

Endpoint:
  POST /chatbot → returns a bot reply for the given user message
"""

from fastapi import APIRouter, Request

from app.schemas import ChatbotRequest, ChatbotResponse

router = APIRouter(tags=["chatbot"])


@router.post(
    "/chatbot",
    response_model=ChatbotResponse,
    summary="Chat with the retail assistant",
    description=(
        "Hybrid chatbot: rule-based keyword matching for high-confidence intents, "
        "ML classifier fallback, and human handoff below 0.4 confidence."
    ),
)
async def chatbot(request: Request, body: ChatbotRequest):
    pipeline = request.app.state.pipeline
    result = pipeline.get_chatbot_response(body.message)
    return ChatbotResponse(
        reply=result["response"],
        intent=result["intent"],
        confidence=result["confidence"],
        method=result["method"],
    )
