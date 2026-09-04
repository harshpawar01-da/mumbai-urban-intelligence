"""
risk_score.py
-------------
Mumbai Environmental Risk Score — project-developed analytical score.

WHAT THIS IS:
  A transparent, explainable risk classification that combines
  daily AQI and weather variables into a single risk level:
    LOW / MODERATE / HIGH / VERY HIGH

WHY WE BUILD THIS:
  AQI alone doesn't tell the full story. Consider:
    - AQI 150 + strong wind   → pollutants dispersing → lower actual risk
    - AQI 150 + no wind       → pollutants trapped    → higher actual risk
    - AQI 150 + high humidity → worsens breathing     → higher actual risk

  This score captures that nuance in a simple, explainable way.

HOW THE SCORE WORKS:
  We assign points across three components:

  Component 1 — AQI Score (0-50 points)
    Based on official CPCB AQI thresholds.
    Higher AQI → more points → higher risk.

  Component 2 — Wind Penalty (-10 to 0 points)
    High wind disperses pollutants → reduces risk.
    Low wind traps pollutants → no reduction.

  Component 3 — Humidity Penalty (0 to 10 points)
    High humidity worsens air quality impact on breathing.
    Adds to score when humidity is high.

  Total score → mapped to risk category:
    0-25   → LOW
    26-45  → MODERATE
    46-65  → HIGH
    66+    → VERY HIGH

IMPORTANT DISCLAIMER:
  This is a project-developed analytical score for portfolio
  demonstration purposes. It is NOT an official health risk
  assessment and should NOT be used for medical decisions.

Run from project root:
  python src/ingestion/risk_score.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUTPUT_DIR = Path("outputs/risk_charts")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Risk score constants
# ---------------------------------------------------------------------------

# AQI component — maps AQI value to a score out of 50
# Based on CPCB official AQI breakpoints
AQI_SCORE_BINS = [
    (0,   50,  5),    # Good        → 5 points
    (51,  100, 15),   # Satisfactory → 15 points
    (101, 200, 30),   # Moderate    → 30 points
    (201, 300, 42),   # Poor        → 42 points
    (301, 400, 48),   # Very Poor   → 48 points
    (401, 500, 50),   # Severe      → 50 points
]

# Wind penalty — high wind = pollutants disperse = reduce score
# Wind speed in km/h
WIND_PENALTY_BINS = [
    (0,   10,   0),   # Calm        → no reduction
    (11,  20,  -3),   # Light       → small reduction
    (21,  30,  -6),   # Moderate    → medium reduction
    (31, 999, -10),   # Strong      → maximum reduction
]

# Humidity addition — high humidity worsens breathing impact
# Humidity in %
HUMIDITY_ADDITION_BINS = [
    (0,   50,  0),    # Low         → no addition
    (51,  70,  3),    # Moderate    → small addition
    (71,  85,  6),    # High        → medium addition
    (86, 100, 10),    # Very High   → maximum addition
]

# Final score → risk category
RISK_THRESHOLDS = [
    (0,  25, "LOW"),
    (26, 45, "MODERATE"),
    (46, 65, "HIGH"),
    (66, 999, "VERY HIGH"),
]

RISK_COLOURS = {
    "LOW":       "#00C853",
    "MODERATE":  "#FFD600",
    "HIGH":      "#FF6D00",
    "VERY HIGH": "#DD2C00",
}


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def _lookup_bin(value, bins):
    """Find the output for a value given a list of (low, high, output) bins."""
    if pd.isna(value):
        return 0
    for low, high, output in bins:
        if low <= value <= high:
            return output
    return 0


def calculate_aqi_score(aqi: float) -> float:
    return _lookup_bin(aqi, AQI_SCORE_BINS)


def calculate_wind_penalty(wind_speed: float) -> float:
    return _lookup_bin(wind_speed, WIND_PENALTY_BINS)


def calculate_humidity_addition(humidity: float) -> float:
    return _lookup_bin(humidity, HUMIDITY_ADDITION_BINS)


def calculate_risk_category(total_score: float) -> str:
    return _lookup_bin(total_score, RISK_THRESHOLDS) or "LOW"


# ---------------------------------------------------------------------------
# Main scoring pipeline
# ---------------------------------------------------------------------------

def build_risk_scores(
    aqi_path,
    weather_path,
):
    """
    Join AQI and weather data, compute risk scores for every station-day.

    Parameters
    ----------
    aqi_path     : path to mumbai_aqi_daily_clean.csv
    weather_path : path to mumbai_weather_daily.csv

    Returns
    -------
    DataFrame with risk scores and components for every station-day.
    """
    # Load
    aqi = pd.read_csv(aqi_path, parse_dates=["date"])
    weather = pd.read_csv(weather_path, parse_dates=["date"])

    # Use reliable days only
    aqi = aqi[aqi["is_reliable"]].copy()

    # Join weather onto AQI by date
    merged = aqi.merge(weather, on="date", how="left")

    print(f"  Merged rows: {len(merged):,}")
    print(f"  Date range : {merged['date'].min().date()} → "
          f"{merged['date'].max().date()}")

    # Calculate each component
    merged["aqi_score"]         = merged["aqi_daily"].apply(calculate_aqi_score)
    merged["wind_penalty"]      = merged["wind_speed_kmh"].apply(calculate_wind_penalty)
    merged["humidity_addition"] = merged["humidity_pct"].apply(calculate_humidity_addition)

    # Total score
    merged["risk_score"] = (
        merged["aqi_score"] +
        merged["wind_penalty"] +
        merged["humidity_addition"]
    ).clip(lower=0)   # score can't go below 0

    # Risk category
    merged["risk_category"] = merged["risk_score"].apply(calculate_risk_category)

    # Ordered category for sorting
    cat_order = ["LOW", "MODERATE", "HIGH", "VERY HIGH"]
    merged["risk_category"] = pd.Categorical(
        merged["risk_category"], categories=cat_order, ordered=True
    )

    return merged


# ---------------------------------------------------------------------------
# Validation — print score breakdown
# ---------------------------------------------------------------------------

def print_risk_summary(df: pd.DataFrame):
    print("\n" + "=" * 55)
    print("  RISK SCORE SUMMARY")
    print("=" * 55)

    print("\n  Distribution across all station-days:")
    dist = df["risk_category"].value_counts().sort_index()
    total = len(df)
    for cat, count in dist.items():
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"    {cat:<12s} {count:>5,}  ({pct:>5.1f}%)  {bar}")

    print("\n  Monthly average risk score (all stations):")
    df["month"] = df["date"].dt.month
    months = ["Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly = df.groupby("month")["risk_score"].mean()
    for m, score in monthly.items():
        bar = "█" * int(score / 2)
        print(f"    {months[m-1]}  {score:>5.1f}  {bar}")

    print("\n  Average risk score by station:")
    station_risk = df.groupby("station_name")["risk_score"].mean().sort_values(ascending=False)
    for station, score in station_risk.items():
        short = station.replace("_MPCB","").replace("_IITM","").replace("_"," ")
        print(f"    {short:<30s} {score:.1f}")

    print("=" * 55)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def chart_risk_distribution(df: pd.DataFrame):
    """Monthly risk category distribution — stacked bar."""
    df = df.copy()
    df["month"] = df["date"].dt.month
    months = ["Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]

    cats = ["LOW", "MODERATE", "HIGH", "VERY HIGH"]

    pivot = (
        df.groupby(["month","risk_category"])
        .size()
        .unstack(fill_value=0)
    )
    # Ensure all categories present
    for cat in cats:
        if cat not in pivot.columns:
            pivot[cat] = 0
    pivot = pivot[cats]

    # Convert to percentages
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(13, 6))
    bottom = np.zeros(len(pivot_pct))

    for cat in cats:
        vals = pivot_pct[cat].values
        ax.bar(pivot_pct.index, vals, bottom=bottom,
               label=cat, color=RISK_COLOURS[cat], width=0.7)
        bottom += vals

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(months)
    ax.set_ylabel("% of Days")
    ax.set_title(
        "Mumbai Environmental Risk Score — Monthly Distribution\n"
        "(Project-developed analytical score — not an official health assessment)",
        fontweight="bold", pad=12
    )
    ax.legend(loc="upper right")
    ax.set_ylim(0, 105)

    plt.tight_layout()
    path = OUTPUT_DIR / "08_risk_monthly.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def chart_risk_by_station(df: pd.DataFrame):
    """Average risk score per station."""
    station_risk = (
        df.groupby("station_name")["risk_score"]
        .mean()
        .sort_values(ascending=True)
    )
    short_names = [
        s.replace("_MPCB","").replace("_IITM","").replace("_"," ")
        for s in station_risk.index
    ]
    colours = [
        RISK_COLOURS["HIGH"] if v > 45
        else RISK_COLOURS["MODERATE"] if v > 25
        else RISK_COLOURS["LOW"]
        for v in station_risk.values
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(short_names, station_risk.values, color=colours, alpha=0.85)

    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_xlabel("Average Risk Score")
    ax.set_title(
        "Average Environmental Risk Score by Station\n"
        "(Project-developed analytical score)",
        fontweight="bold", pad=12
    )
    ax.set_xlim(0, 70)

    patches = [mpatches.Patch(color=RISK_COLOURS[c], label=c)
               for c in ["LOW","MODERATE","HIGH","VERY HIGH"]]
    ax.legend(handles=patches, loc="lower right")

    plt.tight_layout()
    path = OUTPUT_DIR / "09_risk_by_station.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("  RISK SCORING PIPELINE")
    print("=" * 55)

    print("\n[1] Building risk scores...")
    df = build_risk_scores(
        aqi_path     = "data/processed/mumbai_aqi_daily_clean.csv",
        weather_path = "data/processed/mumbai_weather_daily.csv",
    )

    print("\n[2] Summary...")
    print_risk_summary(df)

    print("\n[3] Generating charts...")
    chart_risk_distribution(df)
    chart_risk_by_station(df)

    # Save scored dataset
    out = df[[
        "date","station_name","aqi_daily","aqi_category",
        "temperature_c","rainfall_mm","humidity_pct","wind_speed_kmh",
        "aqi_score","wind_penalty","humidity_addition",
        "risk_score","risk_category"
    ]].copy()
    out.to_csv("data/processed/mumbai_risk_scores.csv", index=False)
    print("\n  Saved: data/processed/mumbai_risk_scores.csv")

    print("\n" + "="*55)
    print("  PHASE 9 COMPLETE")
    print("="*55)
