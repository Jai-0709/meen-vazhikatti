"""
whatsapp.py — Send real WhatsApp alerts to fishermen via Twilio API.

Uses Twilio's WhatsApp sandbox for development. In production, you'd
register a WhatsApp Business number.

Setup:
  1. Create a free Twilio account at https://www.twilio.com/
  2. Go to Messaging → Try it out → Send a WhatsApp message
  3. Follow the sandbox instructions to connect your phone
  4. Copy Account SID, Auth Token, and sandbox number to .env
"""

import os
from datetime import datetime

# Try to import Twilio — it's optional for local development
try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False
    print("⚠ Twilio not installed — WhatsApp sending disabled")


def _get_twilio_client():
    """Get an authenticated Twilio client from environment variables."""
    sid = os.getenv("TWILIO_ACCOUNT_SID")
    token = os.getenv("TWILIO_AUTH_TOKEN")
    if not sid or not token or sid.startswith("AC") and "xxx" in sid:
        return None
    if not TWILIO_AVAILABLE:
        return None
    try:
        return TwilioClient(sid, token)
    except Exception:
        return None


def build_tamil_message(name: str, district: str, zones: list, ocean_data: dict) -> str:
    """
    Build the Tamil WhatsApp message with fishing zone predictions.
    """
    date_str = datetime.now().strftime("%d-%m-%Y")
    safety = "பாதுகாப்பு ✅" if zones and zones[0].get("safe", True) else "கவனம் ⚠️"

    msg = f"""🐟 *மீன் வழிகாட்டி — {district}*
━━━━━━━━━━━━━━━━━━━
வணக்கம் {name}!
📅 {date_str}

"""
    for i, zone in enumerate(zones[:3]):
        rank = "சிறந்தது" if i == 0 else f"இடம் {i+1}"
        prob = zone.get("probability", 0)
        # Color indicator based on probability
        if prob >= 70:
            indicator = "🟢"
        elif prob >= 40:
            indicator = "🟡"
        else:
            indicator = "🔴"

        msg += f"""📍 *இடம் {i+1} ({rank}):*
{zone.get('direction_tamil', '')} திசையில் {zone.get('distance_km', 0)} கி.மீ
மீன்: {zone.get('fish_tamil', '')}
வாய்ப்பு: {prob}% {indicator}

"""

    sst = ocean_data.get("sst", 27.0)
    wave = ocean_data.get("wave_height", 1.0)

    msg += f"""🌊 கடல் நிலை: {safety}
🌡️ கடல் வெப்பம்: {sst}°C
🌊 அலை உயரம்: {wave}m
⛽ எரிபொருள் சேமிப்பு: ~35%

*இன்று மீன் கிடைத்ததா?*
1️⃣ நிறைய | 2️⃣ கொஞ்சம் | 3️⃣ இல்லை"""

    return msg


def send_whatsapp(phone: str, message: str) -> dict:
    """
    Send a WhatsApp message via Twilio.

    Args:
        phone: Phone number with country code (e.g., +919876543210)
        message: The message text

    Returns:
        dict with status and details
    """
    client = _get_twilio_client()
    from_number = os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886")

    if not client:
        print(f"  📱 [DEMO] WhatsApp to {phone}: {message[:80]}...")
        return {
            "status": "demo",
            "message": "Twilio not configured. Message logged locally.",
            "phone": phone,
        }

    try:
        # Format phone for WhatsApp
        to_number = f"whatsapp:{phone}" if not phone.startswith("whatsapp:") else phone

        msg = client.messages.create(
            from_=from_number,
            body=message,
            to=to_number,
        )
        print(f"  ✅ WhatsApp sent to {phone} — SID: {msg.sid}")
        return {
            "status": "sent",
            "sid": msg.sid,
            "phone": phone,
        }
    except Exception as e:
        print(f"  ❌ WhatsApp failed for {phone}: {e}")
        return {
            "status": "failed",
            "error": str(e),
            "phone": phone,
        }


def send_prediction_alert(name: str, phone: str, district: str,
                          zones: list, ocean_data: dict) -> dict:
    """
    Build and send a complete fishing prediction alert.
    """
    message = build_tamil_message(name, district, zones, ocean_data)
    return send_whatsapp(phone, message)
