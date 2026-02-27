"""
satellite.py — Service layer for fetching real-time ocean data.

Wraps the data collection logic from ml/collect_data.py for use by
the FastAPI backend. Provides per-district data fetching.

What is SST and why do fish prefer 24–28°C?
  Sea Surface Temperature (SST) measures the ocean surface heat. Tropical
  fish are ectothermic — their body temperature matches the water. At 24–28°C,
  their metabolism is optimal: they digest food efficiently and are most active.
  Below 22°C, fish become sluggish; above 30°C, dissolved oxygen drops.

What does Chlorophyll-a indicate about fish presence?
  Chlorophyll-a is the green pigment in phytoplankton. Satellite sensors
  measure ocean color to estimate chlorophyll concentration. High chlorophyll
  (>1.5 mg/m³) means a phytoplankton bloom — which attracts zooplankton,
  small fish, and then larger predators. It's the most reliable satellite-
  based proxy for fish aggregation.

Why NOAA ERDDAP?
  ERDDAP is a free, standardized data server run by NOAA/NASA. It provides
  access to hundreds of oceanographic datasets in multiple formats (JSON,
  CSV, NetCDF). No API key needed. It's the gold standard for scientific
  ocean data access.
"""

import os
import sys
import time
import requests
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

TN_DISTRICTS = {
    "Ramanathapuram": {"lat": 9.2, "lon": 79.3},
    "Nagapattinam":   {"lat": 10.7, "lon": 79.8},
    "Cuddalore":      {"lat": 11.7, "lon": 79.8},
    "Thoothukudi":    {"lat": 8.8, "lon": 78.2},
    "Chennai":        {"lat": 13.1, "lon": 80.3},
}

FALLBACK = {
    "sst": 27.0,
    "chlorophyll": 1.5,
    "wind_speed": 12.0,
    "wave_height": 1.2,
    "rainfall": 0.0,
}


def fetch_sst(lat: float, lon: float) -> float:
    """Fetch SST from NOAA ERDDAP."""
    date = (datetime.utcnow() - timedelta(days=2)).strftime("%Y-%m-%dT00:00:00Z")
    url = (
        f"https://coastwatch.pfeg.noaa.gov/erddap/griddap/jplMURSST41.json"
        f"?analysed_sst[({date})][({lat}):1:({lat})][({lon}):1:({lon})]"
    )
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        rows = data.get("table", {}).get("rows", [])
        if rows and len(rows[0]) >= 4 and rows[0][3] is not None:
            return round(float(rows[0][3]), 2)
    except Exception as e:
        print(f"  ⚠ SST API error for ({lat},{lon}): {e}")
    return FALLBACK["sst"]


def fetch_chlorophyll(lat: float, lon: float) -> float:
    """Fetch Chlorophyll-a from NOAA ERDDAP."""
    url = (
        f"https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chla8day.json"
        f"?chlorophyll[(last)][({lat}):1:({lat})][({lon}):1:({lon})]"
    )
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        rows = data.get("table", {}).get("rows", [])
        if rows and len(rows[0]) >= 4 and rows[0][3] is not None:
            return round(float(rows[0][3]), 3)
    except Exception as e:
        print(f"  ⚠ Chlorophyll API error for ({lat},{lon}): {e}")
    return FALLBACK["chlorophyll"]


def fetch_weather(lat: float, lon: float) -> dict:
    """Fetch wind, waves, rainfall from Open-Meteo."""
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&current=wind_speed_10m,precipitation"
        f"&daily=wave_height_max"
        f"&timezone=Asia/Kolkata"
    )
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        wind = data.get("current", {}).get("wind_speed_10m", FALLBACK["wind_speed"])
        rain = data.get("current", {}).get("precipitation", FALLBACK["rainfall"])
        wave = FALLBACK["wave_height"]
        daily = data.get("daily", {})
        if "wave_height_max" in daily and daily["wave_height_max"]:
            wave = daily["wave_height_max"][0] or FALLBACK["wave_height"]
        return {
            "wind_speed": round(float(wind), 1),
            "wave_height": round(float(wave), 2),
            "rainfall": round(float(rain), 1),
        }
    except Exception as e:
        print(f"  ⚠ Weather API error: {e}")
        return {
            "wind_speed": FALLBACK["wind_speed"],
            "wave_height": FALLBACK["wave_height"],
            "rainfall": FALLBACK["rainfall"],
        }


def get_ocean_data(district: str) -> dict:
    """
    Get all ocean data for a district. Returns a dict with all features
    needed for ML prediction.
    """
    if district not in TN_DISTRICTS:
        return {"error": f"Unknown district: {district}"}

    coords = TN_DISTRICTS[district]
    lat, lon = coords["lat"], coords["lon"]

    sst = fetch_sst(lat, lon)
    time.sleep(0.5)
    chl = fetch_chlorophyll(lat, lon)
    time.sleep(0.5)
    weather = fetch_weather(lat, lon)

    return {
        "district": district,
        "latitude": lat,
        "longitude": lon,
        "sst": sst,
        "chlorophyll": chl,
        "wind_speed": weather["wind_speed"],
        "wave_height": weather["wave_height"],
        "rainfall": weather["rainfall"],
        "month": datetime.now().month,
        "timestamp": datetime.now().isoformat(),
    }


def get_all_ocean_data() -> list:
    """Fetch ocean data for all 5 districts."""
    results = []
    for district in TN_DISTRICTS:
        data = get_ocean_data(district)
        results.append(data)
        time.sleep(0.5)
    return results
