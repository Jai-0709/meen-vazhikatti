"""
predictor.py — ML prediction service that loads the trained XGBoost model
and predicts fish presence probability for each fishing zone.

How predict_proba() works:
  model.predict_proba(X) returns a 2D array of shape (n_samples, 2).
  Column 0 = probability of class 0 (no fish).
  Column 1 = probability of class 1 (fish present).
  We use column 1 as our "fishing probability" percentage.
  A threshold of 0.5 is the default decision boundary — if P(fish) > 0.5,
  we classify as "fish present." We display the actual probability to give
  fishermen a confidence level (e.g., 78% vs 52%).

What the features represent oceanographically:
  - sst: Ocean surface temperature — controls fish metabolism
  - chlorophyll: Phytoplankton density — food chain base
  - wind_speed: Affects wave conditions and fish behavior
  - wave_height: Safety concern + fish schooling patterns
  - rainfall: Fresh water influx affects salinity and fish migration
  - month: Seasonal fishing patterns (NE monsoon = best)
  - distance_km: How far from shore — deeper water has different species
  - season_NE/SW: Binary flags for monsoon seasons
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

# ---------------------------------------------------------------------------
# Fishing zones per district (real fishing directions used by TN fishermen)
# ---------------------------------------------------------------------------
ZONES = {
    "Ramanathapuram": [
        {"id": "R1", "direction_tamil": "தெற்கு", "direction_eng": "South", "km": 14,
         "fish_tamil": "வஞ்சரம், சூரை", "fish_eng": "Swordfish, Tuna"},
        {"id": "R2", "direction_tamil": "கிழக்கு", "direction_eng": "East", "km": 9,
         "fish_tamil": "சிறுமீன்", "fish_eng": "Sardines"},
        {"id": "R3", "direction_tamil": "தென்கிழக்கு", "direction_eng": "SE", "km": 20,
         "fish_tamil": "நண்டு, இறால்", "fish_eng": "Crab, Prawn"},
    ],
    "Nagapattinam": [
        {"id": "N1", "direction_tamil": "கிழக்கு", "direction_eng": "East", "km": 12,
         "fish_tamil": "கானாங்கெழுத்தி", "fish_eng": "Mackerel"},
        {"id": "N2", "direction_tamil": "வடகிழக்கு", "direction_eng": "NE", "km": 8,
         "fish_tamil": "சிறுமீன்", "fish_eng": "Sardines"},
    ],
    "Cuddalore": [
        {"id": "C1", "direction_tamil": "கிழக்கு", "direction_eng": "East", "km": 11,
         "fish_tamil": "இராக்கு", "fish_eng": "Reef Fish"},
        {"id": "C2", "direction_tamil": "தென்கிழக்கு", "direction_eng": "SE", "km": 15,
         "fish_tamil": "வஞ்சரம்", "fish_eng": "Swordfish"},
    ],
    "Thoothukudi": [
        {"id": "T1", "direction_tamil": "தென்கிழக்கு", "direction_eng": "SE", "km": 8,
         "fish_tamil": "நண்டு, இறால்", "fish_eng": "Crab, Prawn"},
        {"id": "T2", "direction_tamil": "கிழக்கு", "direction_eng": "East", "km": 16,
         "fish_tamil": "சூரை", "fish_eng": "Tuna"},
    ],
    "Chennai": [
        {"id": "CH1", "direction_tamil": "கிழக்கு", "direction_eng": "East", "km": 10,
         "fish_tamil": "சிறுமீன்", "fish_eng": "Sardines"},
    ],
}

# Global model reference (loaded once at startup)
_model = None
_model_info = None


def load_model():
    """Load the trained XGBoost model from disk."""
    global _model, _model_info
    ml_dir = os.path.join(os.path.dirname(__file__), "..", "..", "ml")
    model_path = os.path.join(ml_dir, "fish_model.pkl")
    info_path = os.path.join(ml_dir, "model_info.json")

    if os.path.exists(model_path):
        _model = joblib.load(model_path)
        print("✅ ML model loaded successfully")
    else:
        print("⚠ fish_model.pkl not found — predictions will use fallback logic")

    if os.path.exists(info_path):
        with open(info_path) as f:
            _model_info = json.load(f)


def get_model_info() -> dict:
    """Return model metadata (accuracy, features, etc.)."""
    if _model_info:
        return _model_info
    return {"error": "Model info not available. Train the model first."}


def predict_for_district(district: str, ocean_data: dict) -> list:
    """
    Predict fish presence probability for each zone in a district.

    Args:
        district: Name of the coastal district
        ocean_data: Dict with keys: sst, chlorophyll, wind_speed, wave_height,
                    rainfall, month

    Returns:
        List of zone predictions sorted by probability (highest first)
    """
    if district not in ZONES:
        return []

    zones = ZONES[district]
    results = []
    month = ocean_data.get("month", datetime.now().month)
    season_NE = 1 if month in [10, 11, 12] else 0
    season_SW = 1 if month in [6, 7, 8, 9] else 0

    for zone in zones:
        # Build feature vector matching the training data schema
        features = {
            "sst": ocean_data.get("sst", 27.0),
            "chlorophyll": ocean_data.get("chlorophyll", 1.5),
            "wind_speed": ocean_data.get("wind_speed", 12.0),
            "wave_height": ocean_data.get("wave_height", 1.2),
            "rainfall": ocean_data.get("rainfall", 0.0),
            "month": month,
            "distance_km": zone["km"],
            "season_NE": season_NE,
            "season_SW": season_SW,
        }

        feature_df = pd.DataFrame([features])

        if _model is not None:
            # predict_proba returns [[P(no_fish), P(fish_present)]]
            # We want column 1 — the probability of fish being present
            proba = _model.predict_proba(feature_df)[0][1]
            probability = round(float(proba) * 100, 1)
        else:
            # Fallback: simple scoring when model is not available
            score = 0
            sst = features["sst"]
            if 24 <= sst <= 28:
                score += 35
            if features["chlorophyll"] > 1.5:
                score += 30
            if season_NE:
                score += 20
            if features["wind_speed"] < 20:
                score += 15
            probability = min(score, 100)

        # Safety check: wave_height < 2.5m AND wind_speed < 30 km/h
        safe = (
            ocean_data.get("wave_height", 1.0) < 2.5
            and ocean_data.get("wind_speed", 10.0) < 30
        )

        results.append({
            "zone_id": zone["id"],
            "direction_tamil": zone["direction_tamil"],
            "direction_eng": zone["direction_eng"],
            "distance_km": zone["km"],
            "fish_tamil": zone["fish_tamil"],
            "fish_eng": zone["fish_eng"],
            "probability": probability,
            "safe": safe,
        })

    # Sort by probability descending (best zone first)
    results.sort(key=lambda z: z["probability"], reverse=True)
    return results


def predict_all_districts(all_ocean_data: list) -> dict:
    """
    Predict for all districts at once.

    Args:
        all_ocean_data: List of ocean_data dicts, one per district.

    Returns:
        Dict mapping district name → list of zone predictions.
    """
    predictions = {}
    for data in all_ocean_data:
        district = data["district"]
        zones = predict_for_district(district, data)
        predictions[district] = {
            "district": district,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "sst": data.get("sst", 27.0),
            "chlorophyll": data.get("chlorophyll", 1.5),
            "wind_speed": data.get("wind_speed", 12.0),
            "wave_height": data.get("wave_height", 1.2),
            "zones": zones,
        }
    return predictions
