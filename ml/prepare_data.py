"""
prepare_data.py — Generates realistic synthetic training data for the
fish presence prediction model.

Marine Biology Background (for project report):
  The Bay of Bengal supports rich marine biodiversity. Fish abundance depends
  on several oceanographic factors:

  1. Sea Surface Temperature (SST): Most commercial fish species in the
     Bay of Bengal (Tuna, Sardines, Mackerel) thrive at 24–28°C. Outside
     this range, fish migrate to more suitable waters.

  2. Chlorophyll-a: Higher chlorophyll means more phytoplankton, which forms
     the base of the marine food chain. Chlorophyll > 1.5 mg/m³ indicates
     productive waters with higher fish density.

  3. Season: The Northeast Monsoon (Oct–Dec) brings nutrient-rich upwelling
     currents along the Tamil Nadu coast, making it the best fishing season.

  4. Wind & Waves: Calm seas (wind < 20 km/h) are better for both fish
     activity and fisherman safety. Rough seas scatter fish schools.

We encode these rules as a scoring system and add noise to create a
realistic binary classification dataset.
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)

N_SAMPLES = 3000  # Total training samples


def generate_training_data() -> pd.DataFrame:
    """
    Generate N_SAMPLES realistic oceanographic data points with labels.

    Features:
      sst           — Sea Surface Temperature (°C), range ~20–32
      chlorophyll   — Chlorophyll-a concentration (mg/m³), range ~0.1–5.0
      wind_speed    — Wind at 10m height (km/h), range ~2–40
      wave_height   — Max wave height (m), range ~0.2–4.0
      rainfall      — Daily rainfall (mm), range ~0–30
      month         — Calendar month (1–12)
      distance_km   — Distance from shore (km), range ~5–30
      season_NE     — Binary: 1 if Northeast Monsoon (Oct–Dec)
      season_SW     — Binary: 1 if Southwest Monsoon (Jun–Sep)

    Target:
      fish_present  — 1 if fish are likely present, 0 otherwise
    """
    print("\n📊 Generating training data with marine biology rules...\n")

    # Generate random feature values within realistic Bay of Bengal ranges
    sst = np.random.uniform(20, 32, N_SAMPLES)
    chlorophyll = np.random.exponential(1.5, N_SAMPLES).clip(0.1, 5.0)
    wind_speed = np.random.uniform(2, 40, N_SAMPLES)
    wave_height = np.random.uniform(0.2, 4.0, N_SAMPLES)
    rainfall = np.random.exponential(3, N_SAMPLES).clip(0, 30)
    month = np.random.randint(1, 13, N_SAMPLES)
    distance_km = np.random.uniform(5, 30, N_SAMPLES)

    # Derived seasonal flags
    season_NE = np.where((month >= 10) & (month <= 12), 1, 0)
    season_SW = np.where((month >= 6) & (month <= 9), 1, 0)

    # --- Scoring system based on marine biology research ---
    score = np.zeros(N_SAMPLES)

    # Rule 1: Optimal SST range for Bay of Bengal fish (24–28°C)
    # Fish are ectothermic — their metabolism depends on water temperature.
    # 24–28°C is the sweet spot for most tropical commercial species.
    score += np.where((sst >= 24) & (sst <= 28), 35, 0)

    # Rule 2: High chlorophyll means productive waters
    # Chlorophyll > 1.5 mg/m³ indicates an algal bloom → more prey fish
    score += np.where(chlorophyll > 1.5, 30, 0)

    # Rule 3: NE Monsoon is the best fishing season in Tamil Nadu
    # Nutrient upwelling along the Coromandel coast peaks during Oct–Dec
    score += season_NE * 20

    # Rule 4: Calm seas are better for fishing
    # Wind < 20 km/h means manageable conditions for small boats
    score += np.where(wind_speed < 20, 15, 0)

    # Rule 5: Moderate distance bonus (sweet spot 8–18 km)
    score += np.where((distance_km >= 8) & (distance_km <= 18), 10, 0)

    # Add stochastic noise to model real-world uncertainty
    # This prevents the model from learning a perfect rule-based function
    noise = np.random.normal(0, 8, N_SAMPLES)
    score += noise

    # Threshold: score > 50 → fish likely present
    fish_present = (score > 50).astype(int)

    # Build DataFrame
    df = pd.DataFrame({
        "sst": np.round(sst, 2),
        "chlorophyll": np.round(chlorophyll, 3),
        "wind_speed": np.round(wind_speed, 1),
        "wave_height": np.round(wave_height, 2),
        "rainfall": np.round(rainfall, 1),
        "month": month,
        "distance_km": np.round(distance_km, 1),
        "season_NE": season_NE,
        "season_SW": season_SW,
        "fish_present": fish_present,
    })

    # Print summary statistics
    pos = fish_present.sum()
    neg = N_SAMPLES - pos
    print(f"  Total samples:  {N_SAMPLES}")
    print(f"  Fish present:   {pos} ({100*pos/N_SAMPLES:.1f}%)")
    print(f"  Fish absent:    {neg} ({100*neg/N_SAMPLES:.1f}%)")
    print(f"  Class ratio:    {pos/neg:.2f}")
    print(f"\n  Feature ranges:")
    print(f"    SST:         {sst.min():.1f} – {sst.max():.1f} °C")
    print(f"    Chlorophyll: {chlorophyll.min():.2f} – {chlorophyll.max():.2f} mg/m³")
    print(f"    Wind:        {wind_speed.min():.1f} – {wind_speed.max():.1f} km/h")
    print(f"    Wave:        {wave_height.min():.2f} – {wave_height.max():.2f} m")

    # Save to CSV
    out_path = os.path.join(os.path.dirname(__file__), "training_data.csv")
    df.to_csv(out_path, index=False)
    print(f"\n✅ Training data saved to {out_path}")
    return df


if __name__ == "__main__":
    generate_training_data()
