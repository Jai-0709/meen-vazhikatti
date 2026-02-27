"""
collect_data.py — Fetches REAL ocean data from free satellite APIs.

Data Sources:
  - NOAA ERDDAP (NASA JPL MUR SST) for Sea Surface Temperature
    SST = Sea Surface Temperature — the temperature of the ocean surface.
    Fish like Tuna, Mackerel prefer 24–28°C (optimal metabolic range).
    NOAA ERDDAP is a free, open scientific data server run by NOAA/NASA.

  - NOAA ERDDAP for Chlorophyll-a concentration
    Chlorophyll-a indicates phytoplankton density — the base of the marine
    food chain. High chlorophyll (>1.5 mg/m³) means more plankton, which
    attracts small fish, which attract larger fish. It's the best proxy for
    fish presence from satellite imagery.

  - Open-Meteo API for wind speed, wave height, and rainfall
    Free weather API — no key needed. Provides marine forecasts.

We use NOAA ERDDAP because it's a standardized, free, government-operated
data server specifically designed for oceanographic research. No API key
required for public datasets.
"""

import os
import sys
import time
import json
import requests
import pandas as pd
from datetime import datetime, timedelta

# Tamil Nadu coastal districts with their representative coordinates
TN_DISTRICTS = {
    "Ramanathapuram": {"lat": 9.2, "lon": 79.3},
    "Nagapattinam":   {"lat": 10.7, "lon": 79.8},
    "Cuddalore":      {"lat": 11.7, "lon": 79.8},
    "Thoothukudi":    {"lat": 8.8, "lon": 78.2},
    "Chennai":        {"lat": 13.1, "lon": 80.3},
}

# Fallback values when APIs are unreachable (realistic Bay of Bengal averages)
FALLBACK = {
    "sst": 27.0,
    "chlorophyll": 1.5,
    "wind_speed": 12.0,
    "wave_height": 1.2,
    "rainfall": 0.0,
}


def fetch_sst(lat: float, lon: float) -> float:
    """
    Fetch Sea Surface Temperature from NOAA ERDDAP (JPL MUR SST v4.1).
    Returns temperature in °C.
    """
    # Use a date 2 days ago to ensure data availability (satellite data lags)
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
        if rows and len(rows[0]) >= 4:
            sst_val = rows[0][3]
            if sst_val is not None:
                return round(float(sst_val), 2)
    except Exception as e:
        print(f"  ⚠ SST API error: {e}")
    return FALLBACK["sst"]


def fetch_chlorophyll(lat: float, lon: float) -> float:
    """
    Fetch Chlorophyll-a from NOAA ERDDAP (MODIS Aqua, 8-day composite).
    Returns mg/m³.
    """
    url = (
        f"https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chla8day.json"
        f"?chlorophyll[(last)][({lat}):1:({lat})][({lon}):1:({lon})]"
    )
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        rows = data.get("table", {}).get("rows", [])
        if rows and len(rows[0]) >= 4:
            chl_val = rows[0][3]
            if chl_val is not None:
                return round(float(chl_val), 3)
    except Exception as e:
        print(f"  ⚠ Chlorophyll API error: {e}")
    return FALLBACK["chlorophyll"]


def fetch_weather(lat: float, lon: float) -> dict:
    """
    Fetch current wind speed, max wave height, and precipitation from Open-Meteo.
    """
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


def collect_all() -> pd.DataFrame:
    """
    Collect ocean data for all Tamil Nadu coastal districts.
    Returns a DataFrame and saves to CSV.
    """
    records = []
    print("\n🛰️  Fetching real-time ocean data from NASA/NOAA satellites...\n")

    for district, coords in TN_DISTRICTS.items():
        print(f"  📡 {district} ({coords['lat']}°N, {coords['lon']}°E)")
        lat, lon = coords["lat"], coords["lon"]

        sst = fetch_sst(lat, lon)
        time.sleep(1)  # Be polite — 1 second delay between API calls

        chl = fetch_chlorophyll(lat, lon)
        time.sleep(1)

        weather = fetch_weather(lat, lon)
        time.sleep(1)

        record = {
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
        records.append(record)
        print(f"    SST={sst}°C  Chl={chl}mg/m³  Wind={weather['wind_speed']}km/h  Wave={weather['wave_height']}m")

    df = pd.DataFrame(records)
    # Ensure ml/ directory exists
    os.makedirs(os.path.join(os.path.dirname(__file__)), exist_ok=True)
    out_path = os.path.join(os.path.dirname(__file__), "todays_ocean_data.csv")
    df.to_csv(out_path, index=False)
    print(f"\n✅ Saved to {out_path}")
    return df


if __name__ == "__main__":
    collect_all()
