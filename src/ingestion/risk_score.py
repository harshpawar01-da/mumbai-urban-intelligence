"""
risk_score.py
-------------
Mumbai Environmental Risk Score: a project-developed analytical score.

WHAT THIS IS:
  A transparent score that combines daily average AQI and weather into
  one risk level: LOW / MODERATE / HIGH / VERY HIGH.

  It is NOT an official health or government risk assessment.

HOW THE SCORE WORKS:
  Component 1 - AQI score (0 to 50 points), by CPCB-style breakpoints
  Component 2 - Wind penalty (-10 to 0 points); stronger wind disperses pollutants
  Component 3 - Humidity addition (0 to 10 points); higher humidity worsens impact

  Total score -> category:  <=25 LOW, <=45 MODERATE, <=65 HIGH, >65 VERY HIGH

BAND RULE:
  Every band uses "value <= upper bound", and the bands are contiguous.
  Each value falls into exactly one band, with no gaps or overlaps.

MISSING INPUTS:
  If AQI, wind or humidity is missing for a station-day, that row is
  dropped and counted. It is never scored as zero.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUTPUT_DIR = Path("outputs/risk_charts")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Band definitions: (upper bound inclusive, points)
# ---------------------------------------------------------------------------

AQI_SCORE_BANDS = [
    (50,     5),     # Good
    (100,   15),     # Satisfactory
    (200,   30),     # Moderate
    (300,   42),     # Poor
    (400,   48),     # Very Poor
    (np.inf, 50),    # Severe
]

WIND_PENALTY_BANDS = [
    (10,      0),    # Calm
    (20,     -3),    # Light
    (30,     -6),    # Moderate
    (np.inf, -10),   # Strong
]

HUMIDITY_ADDITION_BANDS = [
    (50,      0),    # Low
    (70,      3),    # Moderate
    (85,      6),    # High
    (np.inf, 10),    # Very high
]

RISK_CATEGORY_BANDS = [
    (25,     "LOW"),
    (45,     "MODERATE"),
    (65,     "HIGH"),
    (np.inf, "VERY HIGH"),
]

RISK_COLOURS = {
    "LOW":       "#00C853",
    "MODERATE":  "#FFD600",
    "HIGH":      "#FF6D00",
    "VERY HIGH": "#DD2C00",
}


# ---------------------------------------------------------------------------
# Band lookup
# ---------------------------------------------------------------------------

def lookup_band(value, bands):
    """
    Return the band output for a value. Missing input returns NaN,
    not zero. Each value matches exactly one band, because the bands
    are contiguous and use "value <= upper".
    """
    if pd.isna(value):
        return np.nan
    for upper, output in bands:
        if value <= upper:
            return output
    raise ValueError(f"Value {value} did not match any band")  # should never happen


# ---------------------------------------------------------------------------
# Scoring pipeline
# ---------------------------------------------------------------------------

def build_risk_scores(aqi_path, weather_path) -> pd.DataFrame:
    aqi = pd.read_csv(aqi_path, parse_dates=["date"])
    weather = pd.read_csv(weather_path, parse_dates=["date"])

    aqi = aqi[aqi["is_reliable"]].copy()
    merged = aqi.merge(weather, on="date", how="left")

    print(f"  Reliable station-days: {len(merged):,}")

    merged["aqi_score"]         = merged["aqi_daily"].apply(lambda v: lookup_band(v, AQI_SCORE_BANDS))
    merged["wind_penalty"]      = merged["wind_speed_kmh"].apply(lambda v: lookup_band(v, WIND_PENALTY_BANDS))
    merged["humidity_addition"] = merged["humidity_pct"].apply(lambda v: lookup_band(v, HUMIDITY_ADDITION_BANDS))

    # Drop rows where any input is missing, and report how many
    inputs = ["aqi_score", "wind_penalty", "humidity_addition"]
    missing_mask = merged[inputs].isna().any(axis=1)
    print(f"  Dropped for missing inputs: {missing_mask.sum():,}")
    merged = merged[~missing_mask].copy()

    merged["risk_score"] = (
        merged["aqi_score"] + merged["wind_penalty"] + merged["humidity_addition"]
    ).clip(lower=0)

    merged["risk_category"] = merged["risk_score"].apply(
        lambda v: lookup_band(v, RISK_CATEGORY_BANDS)
    )

    cat_order = ["LOW", "MODERATE", "HIGH", "VERY HIGH"]
    merged["risk_category"] = pd.Categorical(
        merged["risk_category"], categories=cat_order, ordered=True
    )

    print(f"  Scored station-days: {len(merged):,}")
    return merged


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_bands(df: pd.DataFrame):
    """Confirm every scored row got exactly one band for each component."""
    assert df["aqi_score"].notna().all(), "AQI score missing for a scored row"
    assert df["wind_penalty"].notna().all(), "Wind penalty missing for a scored row"
    assert df["humidity_addition"].notna().all(), "Humidity addition missing for a scored row"
    assert df["risk_category"].notna().all(), "Risk category missing for a scored row"
    print("  Band validation passed: every scored row maps to one band per component.")


def print_risk_summary(df: pd.DataFrame):
    print("\n" + "=" * 55)
    print("  RISK SCORE SUMMARY")
    print("=" * 55)

    print("\n  Distribution across scored station-days:")
    dist = df["risk_category"].value_counts().sort_index()
    total = len(df)
    for cat, count in dist.items():
        pct = count / total * 100
        bar = "#" * int(pct / 2)
        print(f"    {cat:<12s} {count:>5,}  ({pct:>5.1f}%)  {bar}")

    print("\n  Average risk score by station:")
    station_risk = df.groupby("station_name")["risk_score"].mean().sort_values(ascending=False)
    for station, score in station_risk.items():
        short = station.replace("_MPCB", "").replace("_IITM", "").replace("_", " ")
        print(f"    {short:<30s} {score:.1f}")

    print("=" * 55)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def chart_risk_distribution(df: pd.DataFrame):
    df = df.copy()
    df["month"] = df["date"].dt.month
    months = ["Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]
    cats = ["LOW", "MODERATE", "HIGH", "VERY HIGH"]

    pivot = df.groupby(["month", "risk_category"], observed=False).size().unstack(fill_value=0)
    for cat in cats:
        if cat not in pivot.columns:
            pivot[cat] = 0
    pivot = pivot[cats]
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
        "Mumbai Environmental Risk Score - Monthly Distribution\n"
        "(Project-developed analytical score - not an official health assessment)",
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
    station_risk = df.groupby("station_name")["risk_score"].mean().sort_values(ascending=True)
    short_names = [s.replace("_MPCB", "").replace("_IITM", "").replace("_", " ")
                   for s in station_risk.index]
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
               for c in ["LOW", "MODERATE", "HIGH", "VERY HIGH"]]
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

    print("\n[2] Validating bands...")
    validate_bands(df)

    print("\n[3] Summary...")
    print_risk_summary(df)

    print("\n[4] Generating charts...")
    chart_risk_distribution(df)
    chart_risk_by_station(df)

    out = df[[
        "date", "station_name", "aqi_daily", "aqi_category",
        "temperature_c", "rainfall_mm", "humidity_pct", "wind_speed_kmh",
        "aqi_score", "wind_penalty", "humidity_addition",
        "risk_score", "risk_category"
    ]].copy()
    out.to_csv("data/processed/mumbai_risk_scores.csv", index=False)
    print("\n  Saved: data/processed/mumbai_risk_scores.csv")

    print("\n" + "=" * 55)
    print("  RISK SCORING COMPLETE")
    print("=" * 55)