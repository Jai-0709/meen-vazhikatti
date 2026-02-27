"""
database.py — SQLAlchemy ORM models and database setup for Meen Vazhikatti.

Tables:
  - fishermen: Registered fishermen info
  - predictions: ML prediction results per zone
  - feedback: Fisherman catch feedback
  - alerts_log: WhatsApp alert delivery log
"""

import os
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Boolean,
    DateTime, ForeignKey, Text
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

# ---------------------------------------------------------------------------
# Database connection — defaults to a local SQLite file
# ---------------------------------------------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./meen_vazhikatti.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------

class Fisherman(Base):
    """Registered fisherman profile."""
    __tablename__ = "fishermen"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    phone = Column(String(15), nullable=False, unique=True)
    district = Column(String(50), nullable=False)
    boat_type = Column(String(50), default="Traditional")
    language = Column(String(20), default="Tamil")
    active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    feedback = relationship("Feedback", back_populates="fisherman")
    alerts = relationship("AlertLog", back_populates="fisherman")


class Prediction(Base):
    """Daily ML prediction stored per zone."""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    date = Column(DateTime, default=datetime.utcnow)
    district = Column(String(50), nullable=False)
    zone_id = Column(String(10), nullable=False)
    direction = Column(String(50))
    distance_km = Column(Float)
    fish_species = Column(String(200))
    probability = Column(Float)
    sst = Column(Float)
    chlorophyll = Column(Float)
    wind_speed = Column(Float)
    wave_height = Column(Float)

    # Relationships
    feedback = relationship("Feedback", back_populates="prediction")


class Feedback(Base):
    """Fisherman feedback on a prediction. catch_level: 1=Good, 2=Medium, 3=Poor."""
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    fisherman_id = Column(Integer, ForeignKey("fishermen.id"), nullable=False)
    prediction_id = Column(Integer, ForeignKey("predictions.id"), nullable=True)
    catch_level = Column(Integer, nullable=False)  # 1=Good, 2=Medium, 3=Poor
    created_at = Column(DateTime, default=datetime.utcnow)

    fisherman = relationship("Fisherman", back_populates="feedback")
    prediction = relationship("Prediction", back_populates="feedback")


class AlertLog(Base):
    """Log of every WhatsApp alert sent."""
    __tablename__ = "alerts_log"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    fisherman_id = Column(Integer, ForeignKey("fishermen.id"), nullable=False)
    message = Column(Text)
    status = Column(String(20), default="pending")  # pending / sent / failed
    sent_at = Column(DateTime, default=datetime.utcnow)

    fisherman = relationship("Fisherman", back_populates="alerts")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def init_db():
    """Create all tables if they don't exist yet."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI dependency — yields a DB session and closes it after use."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
