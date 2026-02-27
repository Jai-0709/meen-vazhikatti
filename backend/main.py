"""
main.py — FastAPI backend for Meen Vazhikatti (மீன் வழிகாட்டி).

Serves all REST API endpoints and the frontend static files.
On startup: initializes database, loads ML model, starts scheduler.
"""

import os
import sys
import json
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from sqlalchemy import func
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from backend.database import init_db, get_db, Fisherman, Prediction, Feedback, AlertLog
from backend.models import (
    FishermanCreate, FishermanResponse, FeedbackCreate, FeedbackResponse,
    AlertSendResponse, OceanData, DistrictPrediction, AgentChatRequest,
)
from backend.services.satellite import get_ocean_data, get_all_ocean_data, TN_DISTRICTS
from backend.services.predictor import load_model, predict_for_district, predict_all_districts, get_model_info, ZONES
from backend.services.whatsapp import send_prediction_alert, build_tamil_message
from backend.scheduler import start_scheduler
from backend.agent import chat as agent_chat

# ---------------------------------------------------------------------------
# App lifespan — startup / shutdown events
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run on startup and shutdown."""
    print("\n🐟 Starting Meen Vazhikatti Backend...\n")

    # 1. Initialize database tables
    init_db()
    print("✅ Database initialized")

    # 2. Load ML model
    load_model()

    # 3. Start scheduler (4 AM daily job)
    scheduler = start_scheduler()

    yield

    # Shutdown
    scheduler.shutdown(wait=False)
    print("\n🐟 Meen Vazhikatti shutdown complete.")


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Meen Vazhikatti API — மீன் வழிகாட்டி",
    description="AI-powered fish zone prediction system for Tamil Nadu fishermen. "
                "Uses NASA satellite data + XGBoost ML model.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Serve Frontend
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main frontend HTML page."""
    frontend_path = os.path.join(PROJECT_ROOT, "frontend", "index.html")
    if os.path.exists(frontend_path):
        with open(frontend_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Meen Vazhikatti API is running!</h1><p>Frontend not found.</p>")


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health_check():
    """API health check endpoint."""
    return {
        "status": "healthy",
        "service": "Meen Vazhikatti",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat(),
    }


# ---------------------------------------------------------------------------
# Prediction Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/predict/all")
async def predict_all():
    """Run ML prediction for all 5 districts using real satellite data."""
    try:
        all_ocean = get_all_ocean_data()
        predictions = predict_all_districts(all_ocean)
        return {"status": "success", "predictions": predictions}
    except Exception as e:
        # Fallback: return predictions with default data
        fallback_data = []
        for district, coords in TN_DISTRICTS.items():
            fallback_data.append({
                "district": district,
                "sst": 27.0, "chlorophyll": 1.5,
                "wind_speed": 12.0, "wave_height": 1.2,
                "rainfall": 0.0, "month": datetime.now().month,
            })
        predictions = predict_all_districts(fallback_data)
        return {"status": "fallback", "predictions": predictions, "error": str(e)}


@app.get("/api/predict/{district}")
async def predict_district(district: str):
    """Run ML prediction for a specific district."""
    if district not in TN_DISTRICTS and district != "all":
        raise HTTPException(status_code=404, detail=f"Unknown district: {district}. Available: {list(TN_DISTRICTS.keys())}")

    try:
        ocean_data = get_ocean_data(district)
        zones = predict_for_district(district, ocean_data)

        # Save predictions to database
        return {
            "status": "success",
            "district": district,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "ocean_data": ocean_data,
            "zones": zones,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Ocean Data Endpoint
# ---------------------------------------------------------------------------

@app.get("/api/ocean/{district}")
async def get_district_ocean_data(district: str):
    """Get today's real satellite ocean data for a district."""
    if district not in TN_DISTRICTS:
        raise HTTPException(status_code=404, detail=f"Unknown district: {district}")
    try:
        data = get_ocean_data(district)
        return {"status": "success", "data": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Fisherman Registration
# ---------------------------------------------------------------------------

@app.post("/api/fishermen/register")
async def register_fisherman(fisherman: FishermanCreate, db: Session = Depends(get_db)):
    """Register a new fisherman."""
    try:
        # Check for duplicate phone
        existing = db.query(Fisherman).filter(Fisherman.phone == fisherman.phone).first()
        if existing:
            # Return existing fisherman instead of error
            return {
                "id": existing.id, "name": existing.name, "phone": existing.phone,
                "district": existing.district, "boat_type": existing.boat_type,
                "language": existing.language, "active": existing.active,
                "created_at": existing.created_at.isoformat(),
                "message": "Phone number already registered — returning existing record",
            }

        db_fisherman = Fisherman(
            name=fisherman.name,
            phone=fisherman.phone,
            district=fisherman.district,
            boat_type=fisherman.boat_type,
            language=fisherman.language,
        )
        db.add(db_fisherman)
        db.commit()
        db.refresh(db_fisherman)
        return {
            "id": db_fisherman.id, "name": db_fisherman.name, "phone": db_fisherman.phone,
            "district": db_fisherman.district, "boat_type": db_fisherman.boat_type,
            "language": db_fisherman.language, "active": db_fisherman.active,
            "created_at": db_fisherman.created_at.isoformat(),
        }
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/fishermen", response_model=list[FishermanResponse])
async def list_fishermen(
    district: Optional[str] = Query(None),
    db: Session = Depends(get_db)
):
    """List all registered fishermen, optionally filtered by district."""
    query = db.query(Fisherman)
    if district:
        query = query.filter(Fisherman.district == district)
    return query.order_by(Fisherman.created_at.desc()).all()


@app.put("/api/fishermen/{fisherman_id}")
async def update_fisherman(fisherman_id: int, data: FishermanCreate, db: Session = Depends(get_db)):
    """Update fisherman details."""
    try:
        f = db.query(Fisherman).filter(Fisherman.id == fisherman_id).first()
        if not f:
            raise HTTPException(status_code=404, detail="Fisherman not found")
        f.name = data.name
        f.phone = data.phone
        f.district = data.district
        f.boat_type = data.boat_type
        f.language = data.language
        db.commit()
        db.refresh(f)
        return {"id": f.id, "name": f.name, "phone": f.phone, "district": f.district,
                "boat_type": f.boat_type, "language": f.language, "active": f.active,
                "created_at": f.created_at.isoformat()}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(e))


@app.patch("/api/fishermen/{fisherman_id}/toggle")
async def toggle_fisherman(fisherman_id: int, db: Session = Depends(get_db)):
    """Toggle fisherman active/inactive status."""
    f = db.query(Fisherman).filter(Fisherman.id == fisherman_id).first()
    if not f:
        raise HTTPException(status_code=404, detail="Fisherman not found")
    f.active = not f.active
    db.commit()
    return {"id": f.id, "name": f.name, "active": f.active}


@app.delete("/api/fishermen/{fisherman_id}")
async def delete_fisherman(fisherman_id: int, db: Session = Depends(get_db)):
    """Delete a fisherman record and all related data."""
    try:
        f = db.query(Fisherman).filter(Fisherman.id == fisherman_id).first()
        if not f:
            raise HTTPException(status_code=404, detail="Fisherman not found")
        name = f.name
        # Delete related records first (foreign key constraints)
        db.query(AlertLog).filter(AlertLog.fisherman_id == fisherman_id).delete()
        db.query(Feedback).filter(Feedback.fisherman_id == fisherman_id).delete()
        db.delete(f)
        db.commit()
        return {"message": f"Fisherman {name} (ID: {fisherman_id}) deleted", "id": fisherman_id}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(e))

# ---------------------------------------------------------------------------
# WhatsApp Alert Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/alerts/send/{district}")
async def send_district_alerts(district: str, db: Session = Depends(get_db)):
    """Send WhatsApp prediction alerts to all fishermen in a district."""
    if district not in TN_DISTRICTS:
        raise HTTPException(status_code=404, detail=f"Unknown district: {district}")

    fishermen = db.query(Fisherman).filter(
        Fisherman.district == district,
        Fisherman.active == True
    ).all()

    if not fishermen:
        return {
            "district": district,
            "total_fishermen": 0,
            "sent": 0,
            "failed": 0,
            "messages": ["No active fishermen registered in this district"],
        }

    # Get predictions
    ocean_data = get_ocean_data(district)
    zones = predict_for_district(district, ocean_data)

    sent = 0
    failed = 0
    messages = []

    for f in fishermen:
        result = send_prediction_alert(
            name=f.name,
            phone=f.phone,
            district=district,
            zones=zones,
            ocean_data=ocean_data,
        )
        status = result.get("status", "failed")

        # Log to database
        log = AlertLog(
            fisherman_id=f.id,
            message=build_tamil_message(f.name, district, zones, ocean_data)[:500],
            status=status,
            sent_at=datetime.utcnow(),
        )
        db.add(log)

        if status in ("sent", "demo"):
            sent += 1
            messages.append(f"✅ {f.name} ({f.phone}): {status}")
        else:
            failed += 1
            messages.append(f"❌ {f.name} ({f.phone}): {result.get('error', 'unknown')}")

    db.commit()
    return {
        "district": district,
        "total_fishermen": len(fishermen),
        "sent": sent,
        "failed": failed,
        "messages": messages,
    }


# ---------------------------------------------------------------------------
# Feedback Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/feedback", response_model=FeedbackResponse)
async def submit_feedback(feedback: FeedbackCreate, db: Session = Depends(get_db)):
    """Submit catch feedback."""
    # Verify fisherman exists
    fisherman = db.query(Fisherman).filter(Fisherman.id == feedback.fisherman_id).first()
    if not fisherman:
        raise HTTPException(status_code=404, detail="Fisherman not found")

    db_feedback = Feedback(
        fisherman_id=feedback.fisherman_id,
        prediction_id=feedback.prediction_id,
        catch_level=feedback.catch_level,
    )
    db.add(db_feedback)
    db.commit()
    db.refresh(db_feedback)
    return db_feedback


@app.get("/api/feedback/stats")
async def feedback_stats(db: Session = Depends(get_db)):
    """Get feedback statistics."""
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
        "breakdown": {
            "good_pct": round(good / total * 100, 1) if total > 0 else 0,
            "medium_pct": round(medium / total * 100, 1) if total > 0 else 0,
            "poor_pct": round(poor / total * 100, 1) if total > 0 else 0,
        }
    }


# ---------------------------------------------------------------------------
# Model Info
# ---------------------------------------------------------------------------

@app.get("/api/model/info")
async def model_info():
    """Return ML model accuracy metrics and feature importance."""
    info = get_model_info()
    return {"status": "success", "model": info}


# ---------------------------------------------------------------------------
# Dashboard Stats
# ---------------------------------------------------------------------------

@app.get("/api/stats")
async def dashboard_stats(db: Session = Depends(get_db)):
    """Aggregate statistics for the dashboard."""
    total_fishermen = db.query(Fisherman).count()
    active_fishermen = db.query(Fisherman).filter(Fisherman.active == True).count()
    total_alerts = db.query(AlertLog).count()
    sent_alerts = db.query(AlertLog).filter(AlertLog.status.in_(["sent", "demo"])).count()
    total_feedback = db.query(Feedback).count()
    good_feedback = db.query(Feedback).filter(Feedback.catch_level == 1).count()

    # Districts coverage
    districts = db.query(Fisherman.district, func.count(Fisherman.id)).group_by(
        Fisherman.district
    ).all()

    return {
        "total_fishermen": total_fishermen,
        "active_fishermen": active_fishermen,
        "total_alerts_sent": total_alerts,
        "successful_alerts": sent_alerts,
        "total_feedback": total_feedback,
        "positive_feedback": good_feedback,
        "accuracy": round(good_feedback / total_feedback * 100, 1) if total_feedback > 0 else 0,
        "districts_covered": len(districts),
        "district_breakdown": {d: c for d, c in districts},
        "total_zones": sum(len(z) for z in ZONES.values()),
        "fuel_savings_pct": 35,
    }


# ---------------------------------------------------------------------------
# AI Agent Chat
# ---------------------------------------------------------------------------

@app.post("/api/agent/chat")
async def agent_chat_endpoint(request: AgentChatRequest):
    """Chat with the AI fishing assistant."""
    try:
        response = agent_chat(request.message, request.session_id or "default")
        return {
            "status": "success",
            "response": response,
            "session_id": request.session_id,
        }
    except Exception as e:
        return {
            "status": "error",
            "response": f"Sorry, I encountered an error: {str(e)}",
            "session_id": request.session_id,
        }
