"""
agent.py — Agno AI Agent for conversational fishing assistance.

This agent uses OpenAI GPT-4o-mini to provide a conversational interface
for fishermen and administrators. It can:
  - Get current ocean data
  - Predict best fishing zones
  - Send WhatsApp alerts
  - Check feedback statistics

Note: Requires OPENAI_API_KEY in .env to fully work. Falls back to a
simple rule-based response if the API key is not set.
"""

import os
from datetime import datetime

# ---------------------------------------------------------------------------
# Agent Tools — functions the AI agent can call
# ---------------------------------------------------------------------------

def tool_get_ocean_data(district: str) -> dict:
    """Get real-time ocean data for a district."""
    from backend.services.satellite import get_ocean_data
    return get_ocean_data(district)


def tool_predict_zones(district: str) -> list:
    """Predict best fishing zones for a district."""
    from backend.services.satellite import get_ocean_data
    from backend.services.predictor import predict_for_district
    ocean_data = get_ocean_data(district)
    return predict_for_district(district, ocean_data)


def tool_get_feedback_stats() -> dict:
    """Get catch feedback statistics."""
    from backend.database import SessionLocal, Feedback
    db = SessionLocal()
    try:
        total = db.query(Feedback).count()
        good = db.query(Feedback).filter(Feedback.catch_level == 1).count()
        medium = db.query(Feedback).filter(Feedback.catch_level == 2).count()
        poor = db.query(Feedback).filter(Feedback.catch_level == 3).count()
        return {
            "total_feedback": total,
            "good": good,
            "medium": medium,
            "poor": poor,
            "accuracy": round(good / total * 100, 1) if total > 0 else 0,
        }
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Conversation store
# ---------------------------------------------------------------------------
_conversations: dict = {}


def chat(message: str, session_id: str = "default") -> str:
    """
    Process a chat message. Tries OpenAI via Agno framework first,
    falls back to a simple keyword-based response.
    """
    # Try using Agno + OpenAI
    api_key = os.getenv("OPENAI_API_KEY", "")
    if api_key and not api_key.startswith("sk-your"):
        try:
            return _agno_chat(message, session_id, api_key)
        except Exception as e:
            print(f"Agno agent error: {e}")

    # Fallback: keyword-based response
    return _fallback_chat(message, session_id)


def _agno_chat(message: str, session_id: str, api_key: str) -> str:
    """Use Agno framework with OpenAI for smart responses."""
    try:
        from agno.agent import Agent
        from agno.models.openai import OpenAIChat

        agent = Agent(
            model=OpenAIChat(id="gpt-4o-mini", api_key=api_key),
            description="You are மீன் வழிகாட்டி, an AI assistant for Tamil Nadu fishermen. Help predict fishing zones, send alerts, and analyze catch data. Respond in a friendly, helpful manner. You can respond in both Tamil and English.",
            instructions=[
                "Help fishermen find the best fishing zones",
                "Explain ocean conditions in simple terms",
                "Provide safety warnings when conditions are dangerous",
                "Be encouraging and supportive",
            ],
        )
        response = agent.run(message)
        return response.content if hasattr(response, 'content') else str(response)
    except Exception as e:
        print(f"Agno error: {e}")
        return _fallback_chat(message, session_id)


def _fallback_chat(message: str, session_id: str) -> str:
    """Simple keyword-based fallback when OpenAI is not available."""
    msg_lower = message.lower()

    if any(w in msg_lower for w in ["predict", "zone", "fishing", "மீன்", "இடம்"]):
        return ("🐟 I can predict the best fishing zones! Use the Prediction page "
                "on the dashboard to see real-time ML predictions for each district.\n\n"
                "Or ask me about a specific district like 'predict Ramanathapuram'.")

    if any(w in msg_lower for w in ["ocean", "sst", "temperature", "கடல்"]):
        return ("🌊 I can show you current ocean conditions! The satellite data includes:\n"
                "• SST (Sea Surface Temperature) — fish prefer 24-28°C\n"
                "• Chlorophyll — measures food availability\n"
                "• Wind and wave conditions for safety\n\n"
                "Check the Live Zone Map page for real-time data.")

    if any(w in msg_lower for w in ["whatsapp", "alert", "message", "அலர்ட்"]):
        return ("📱 WhatsApp alerts are sent daily at 4 AM IST to all registered "
                "fishermen. You can also send alerts manually from the Alert Panel.\n\n"
                "Make sure Twilio is configured in your .env file.")

    if any(w in msg_lower for w in ["help", "what", "who", "என்ன", "உதவி"]):
        return ("🐟 வணக்கம்! I'm Meen Vazhikatti (மீன் வழிகாட்டி) — your AI fishing assistant!\n\n"
                "I can help with:\n"
                "🗺️ Predicting best fishing zones\n"
                "🛰️ Showing real-time ocean data\n"
                "📱 Sending WhatsApp alerts\n"
                "📊 Analyzing catch feedback\n\n"
                "What would you like to know?")

    if any(w in msg_lower for w in ["hello", "hi", "hey", "வணக்கம்"]):
        return ("🐟 வணக்கம்! Welcome to Meen Vazhikatti!\n"
                "How can I help you today? You can ask about fishing zones, "
                "ocean conditions, or WhatsApp alerts.")

    return ("🐟 I'm Meen Vazhikatti, your fishing assistant! "
            "I can help with fishing zone predictions, ocean data, and alerts. "
            "Try asking:\n"
            '• "Where should I fish today?"\n'
            '• "What are ocean conditions in Ramanathapuram?"\n'
            '• "How do I send WhatsApp alerts?"')
