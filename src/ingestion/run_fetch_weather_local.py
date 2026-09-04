"""
run_fetch_weather_local.py
--------------------------
Run this script on YOUR LAPTOP to fetch real Mumbai weather data.

Steps:
  1. Open terminal in your project folder
  2. pip install requests pandas
  3. python src/ingestion/run_fetch_weather_local.py
  4. Check data/processed/ for the output CSVs

This calls Open-Meteo's free historical API — no signup, no API key needed.
"""

import requests
import pandas as pd
from pathlib import Path

# ── Config ──────────────────────────────────────────────────────────────────
MUMBAI_LAT  = 19.076
MUMBAI_LON  = 72.877
START_DATE  = "2017-01-01"
END_DATE    = "2023-12-31"
OUTPUT_DIR  = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── API call ─────────────────────────────────────────────────────────────────
print("Fetching Mumbai weather from Open-Meteo...")

params = {
    "latitude":        MUMBAI_LAT,
    "longitude":       MUMBAI_LON,
    "start_date":      START_DATE,
    "end_date":        END_DATE,
    "hourly":          "temperature_2m,precipitation,relative_humidity_2m,wind_speed_10m,wind_direction_10m",
    "timezone":        "Asia/Kolkata",
    "wind_speed_unit": "kmh",
}

response = requests.get(
    "https://archive-api.open-meteo.com/v1/archive",
    params=params,
    timeout=60,
)
response.raise_for_status()
data = response.json()

# ── Build hourly DataFrame ───────────────────────────────────────────────────
hourly = data["hourly"]
df_hourly = pd.DataFrame(hourly)
df_hourly["datetime"] = pd.to_datetime(df_hourly["time"])
df_hourly = df_hourly.drop(columns=["time"]).rename(columns={
    "temperature_2m":       "temperature_c",
    "precipitation":        "rainfall_mm",
    "relative_humidity_2m": "humidity_pct",
    "wind_speed_10m":       "wind_speed_kmh",
    "wind_direction_10m":   "wind_direction_deg",
})

print(f"Hourly records: {len(df_hourly):,}")
df_hourly.to_csv(OUTPUT_DIR / "mumbai_weather_hourly.csv", index=False)
print("Saved: data/processed/mumbai_weather_hourly.csv")

# ── Aggregate to daily ───────────────────────────────────────────────────────
df_hourly["date"] = df_hourly["datetime"].dt.date
df_daily = df_hourly.groupby("date").agg(
    temperature_c      =("temperature_c",      "mean"),
    rainfall_mm        =("rainfall_mm",        "sum"),
    humidity_pct       =("humidity_pct",       "mean"),
    wind_speed_kmh     =("wind_speed_kmh",     "mean"),
    wind_direction_deg =("wind_direction_deg", "mean"),
).reset_index()
df_daily["date"] = pd.to_datetime(df_daily["date"])

print(f"Daily records  : {len(df_daily):,}")
df_daily.to_csv(OUTPUT_DIR / "mumbai_weather_daily.csv", index=False)
print("Saved: data/processed/mumbai_weather_daily.csv")
print("\nDone! Replace the simulated weather file with this one.")
