"""
models.py — Pydantic schemas for API request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


# ---------------------------------------------------------------------------
# Fisherman Schemas
# ---------------------------------------------------------------------------

class FishermanCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    phone: str = Field(..., min_length=5, max_length=20)
    district: str
    boat_type: str = "Traditional"
    language: str = "Tamil"


class FishermanResponse(BaseModel):
    id: int
    name: str
    phone: str
    district: str
    boat_type: str
    language: str
    active: bool
    created_at: datetime

    class Config:
        from_attributes = True


# ---------------------------------------------------------------------------
# Prediction Schemas
# ---------------------------------------------------------------------------

class ZonePrediction(BaseModel):
    zone_id: str
    direction_tamil: str
    direction_eng: str
    distance_km: float
    fish_tamil: str
    fish_eng: str
    probability: float
    safe: bool


class DistrictPrediction(BaseModel):
    district: str
    date: str
    sst: float
    chlorophyll: float
    wind_speed: float
    wave_height: float
    zones: List[ZonePrediction]


# ---------------------------------------------------------------------------
# Feedback Schemas
# ---------------------------------------------------------------------------

class FeedbackCreate(BaseModel):
    fisherman_id: int
    prediction_id: Optional[int] = None
    catch_level: int = Field(..., ge=1, le=3)  # 1=Good, 2=Medium, 3=Poor


class FeedbackResponse(BaseModel):
    id: int
    fisherman_id: int
    prediction_id: Optional[int]
    catch_level: int
    created_at: datetime

    class Config:
        from_attributes = True


# ---------------------------------------------------------------------------
# Alert Schemas
# ---------------------------------------------------------------------------

class AlertSendResponse(BaseModel):
    district: str
    total_fishermen: int
    sent: int
    failed: int
    messages: List[str]


# ---------------------------------------------------------------------------
# Ocean Data Schemas
# ---------------------------------------------------------------------------

class OceanData(BaseModel):
    district: str
    sst: float
    chlorophyll: float
    wind_speed: float
    wave_height: float
    rainfall: float
    timestamp: str


# ---------------------------------------------------------------------------
# Agent Chat Schema
# ---------------------------------------------------------------------------

class AgentChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"
