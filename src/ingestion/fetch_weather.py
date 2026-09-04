"""
fetch_weather.py
----------------
Fetches historical hourly weather data for Mumbai from the Open-Meteo API.

Why Open-Meteo?
  - Free, no API key, no signup
  - ERA5 reanalysis data from 1940 to present
  - Consistent and gap-free (unlike station-based IMD data)
  - Simple HTTP GET — easy to reproduce

What we fetch (hourly, 2017-2023):
  - temperature_2m        : Air temperature at 2m height (°C)
  - precipitation         : Rainfall (mm)
  - relative_humidity_2m  : Relative humidity (%)
  - wind_speed_10m        : Wind speed at 10m height (km/h)
  - wind_direction_10m    : Wind direction (degrees)

Output: Clean DataFrame with one row per hour, saved as CSV.
"""

import requests
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MUMBAI_LAT  = 19.076
MUMBAI_LON  = 72.877
TIMEZONE    = "Asia/Kolkata"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

HOURLY_VARIABLES = [
    "temperature_2m",
    "precipitation",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
]

# Rename API variable names → clean column names for our dataset
COLUMN_RENAME = {
    "temperature_2m":       "temperature_c",
    "precipitation":        "rainfall_mm",
    "relative_humidity_2m": "humidity_pct",
    "wind_speed_10m":       "wind_speed_kmh",
    "wind_direction_10m":   "wind_direction_deg",
}


# ---------------------------------------------------------------------------
# Core fetch function
# ---------------------------------------------------------------------------

def fetch_weather(
    start_date: str,
    end_date: str,
    lat: float = MUMBAI_LAT,
    lon: float = MUMBAI_LON,
) -> pd.DataFrame:
    """
    Fetch hourly weather data from Open-Meteo for a date range.

    Parameters
    ----------
    start_date : "YYYY-MM-DD"
    end_date   : "YYYY-MM-DD"
    lat, lon   : coordinates (default = Mumbai city centre)

    Returns
    -------
    pd.DataFrame with columns:
        datetime, temperature_c, rainfall_mm, humidity_pct,
        wind_speed_kmh, wind_direction_deg
    """
    params = {
        "latitude":        lat,
        "longitude":       lon,
        "start_date":      start_date,
        "end_date":        end_date,
        "hourly":          ",".join(HOURLY_VARIABLES),
        "timezone":        TIMEZONE,
        "wind_speed_unit": "kmh",
    }

    print(f"  Calling Open-Meteo API: {start_date} → {end_date}")
    response = requests.get(API_URL, params=params, timeout=60)

    # Raise an error if the API returned a non-200 status
    if response.status_code != 200:
        raise RuntimeError(
            f"Open-Meteo API error {response.status_code}: {response.text[:300]}"
        )

    data = response.json()

    # The API returns {"hourly": {"time": [...], "temperature_2m": [...], ...}}
    hourly = data.get("hourly")
    if not hourly:
        raise ValueError("No 'hourly' key in API response. Check parameters.")

    # Build DataFrame from the response
    df = pd.DataFrame(hourly)

    # Parse the time column into proper datetime
    df["datetime"] = pd.to_datetime(df["time"])
    df = df.drop(columns=["time"])

    # Rename columns to our standard names
    df = df.rename(columns=COLUMN_RENAME)

    # Reorder columns
    cols = ["datetime"] + list(COLUMN_RENAME.values())
    df = df[cols]

    df = df.sort_values("datetime").reset_index(drop=True)

    print(f"  ✓  {len(df):,} hourly records fetched")
    print(f"     Range    : {df['datetime'].min()} → {df['datetime'].max()}")
    print(f"     Temp     : {df['temperature_c'].min():.1f}°C – {df['temperature_c'].max():.1f}°C")
    print(f"     Rainfall : max {df['rainfall_mm'].max():.1f} mm/hr")
    print(f"     Humidity : {df['humidity_pct'].min():.0f}% – {df['humidity_pct'].max():.0f}%")

    return df


# ---------------------------------------------------------------------------
# Daily aggregation
# ---------------------------------------------------------------------------

def aggregate_to_daily(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse hourly weather into daily summaries.

    Why daily?
      Our AQI data will also be aggregated to daily for analysis and
      forecasting. Weather and AQI need to be on the same time grain
      to join and correlate them.

    Aggregation rules:
      temperature → mean (avg daily temp)
      rainfall    → sum  (total daily rainfall)
      humidity    → mean (avg daily humidity)
      wind_speed  → mean (avg daily wind)
      wind_dir    → mean (avg daily direction — simplified)
    """
    df = df_hourly.copy()
    df["date"] = df["datetime"].dt.date

    daily = df.groupby("date").agg(
        temperature_c      =("temperature_c",      "mean"),
        rainfall_mm        =("rainfall_mm",        "sum"),
        humidity_pct       =("humidity_pct",       "mean"),
        wind_speed_kmh     =("wind_speed_kmh",     "mean"),
        wind_direction_deg =("wind_direction_deg", "mean"),
    ).reset_index()

    daily["date"] = pd.to_datetime(daily["date"])

    # Round to sensible precision
    daily["temperature_c"]      = daily["temperature_c"].round(1)
    daily["rainfall_mm"]        = daily["rainfall_mm"].round(2)
    daily["humidity_pct"]       = daily["humidity_pct"].round(1)
    daily["wind_speed_kmh"]     = daily["wind_speed_kmh"].round(1)
    daily["wind_direction_deg"] = daily["wind_direction_deg"].round(0)

    print(f"\n  Daily summary: {len(daily):,} days")
    print(f"  Rainy days (>1mm): {(daily['rainfall_mm'] > 1).sum():,}")
    print(f"  Max single-day rainfall: {daily['rainfall_mm'].max():.1f} mm")

    return daily
