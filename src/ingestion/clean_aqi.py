"""
clean_aqi.py
------------
Cleaning and validation module for the Mumbai AQI dataset.

Why cleaning matters:
  Raw sensor data is messy. Before any analysis or forecasting,
  we must handle:
    1. Impossible values (AQI of 2023.0 is clearly a data error)
    2. Short gaps  → safe to interpolate (sensor blipped for 1-3 hours)
    3. Long gaps   → NOT safe to interpolate (sensor was offline for days)
    4. Duplicate timestamps
    5. Partial years that would bias annual averages

This module produces a clean, analysis-ready daily AQI dataset.
Hourly → Daily aggregation happens here because:
  - Our weather data is daily
  - Forecasting works better on daily averages
  - Daily AQI is what CPCB officially reports
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants — AQI rules
# ---------------------------------------------------------------------------

# India AQI scale: 0-500. Values outside this are instrument errors.
AQI_MIN = 0
AQI_MAX = 500

# Gap thresholds for interpolation decision
SHORT_GAP_HOURS = 3    # gaps <= 3 hours → interpolate
LONG_GAP_HOURS  = 24   # gaps > 24 hours → flag entire day as unreliable

# Minimum hourly readings per day to trust the daily average
# 24 hours in a day — we require at least 18 valid readings (75%)
MIN_HOURLY_COVERAGE = 18


# ---------------------------------------------------------------------------
# Step 1 — Remove impossible values
# ---------------------------------------------------------------------------

def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag AQI values outside the valid 0-500 range as missing.

    Why not just delete them?
    Deleting rows changes the structure. Flagging them as NaN lets
    the downstream gap-filling logic handle them consistently.

    Example caught: value of 2023.0 we saw in the raw data —
    almost certainly the year number got written into a data cell.
    """
    df = df.copy()

    before = df["value"].notna().sum()

    # Values outside valid range → treat as missing
    bad_mask = (df["value"] < AQI_MIN) | (df["value"] > AQI_MAX)
    bad_count = bad_mask.sum()

    df.loc[bad_mask, "value"]      = np.nan
    df.loc[bad_mask, "is_missing"] = True

    after = df["value"].notna().sum()

    print(f"  Outlier removal: {bad_count:,} values flagged "
          f"(outside {AQI_MIN}–{AQI_MAX})")
    print(f"  Valid readings : {before:,} → {after:,}")

    return df


# ---------------------------------------------------------------------------
# Step 2 — Interpolate short gaps only
# ---------------------------------------------------------------------------

def interpolate_short_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill short gaps (<=3 consecutive missing hours) using linear interpolation.

    Why only short gaps?
    If a sensor is offline for 1-3 hours, the true AQI probably changed
    gradually — interpolating is reasonable.

    If a sensor is offline for 6+ hours or days, we have no idea what
    happened. Fabricating those values would corrupt the analysis.

    We process each station separately because gaps in one station
    should not influence another station's values.
    """
    df = df.copy()
    filled_total = 0

    for station in df["station_name"].unique():
        mask = df["station_name"] == station
        station_df = df.loc[mask].copy()

        # Sort by datetime to ensure correct gap detection
        station_df = station_df.sort_values("datetime")

        before_nulls = station_df["value"].isna().sum()

        # interpolate with limit= fills only gaps <= N consecutive NaNs
        station_df["value"] = (
            station_df["value"]
            .interpolate(method="linear", limit=SHORT_GAP_HOURS)
        )

        after_nulls = station_df["value"].isna().sum()
        filled = before_nulls - after_nulls
        filled_total += filled

        # Update is_missing: if we filled the value, it's no longer missing
        station_df.loc[station_df["value"].notna(), "is_missing"] = False

        df.loc[mask] = station_df

    print(f"  Short gap fill : {filled_total:,} hourly slots interpolated "
          f"(gaps ≤ {SHORT_GAP_HOURS} hrs)")
    return df


# ---------------------------------------------------------------------------
# Step 3 — Aggregate hourly → daily
# ---------------------------------------------------------------------------

def aggregate_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse hourly readings into daily AQI averages per station.

    Quality rule applied here:
      If fewer than 18 of 24 hourly readings are valid for a given
      station-day, we mark that day's AQI as NaN (unreliable).

    Why 18? That's 75% coverage. Below that, the daily average
    could be significantly biased by what time of day had data.
    For example, if only nighttime hours have data (lower traffic,
    lower AQI), the daily average would look artificially good.
    """
    df = df.copy()
    df["date"] = df["datetime"].dt.date

    daily_records = []

    for (station, date), group in df.groupby(["station_name", "date"]):
        valid_readings = group["value"].dropna()
        n_valid        = len(valid_readings)
        n_total        = len(group)   # should be 24

        if n_valid >= MIN_HOURLY_COVERAGE:
            aqi_daily    = round(valid_readings.mean(), 1)
            is_reliable  = True
        else:
            aqi_daily    = np.nan
            is_reliable  = False

        daily_records.append({
            "date":           pd.Timestamp(date),
            "station_name":   station,
            "aqi_daily":      aqi_daily,
            "hourly_coverage": n_valid,       # how many hours had data
            "is_reliable":    is_reliable,    # False = don't use in analysis
        })

    daily = pd.DataFrame(daily_records)
    daily = daily.sort_values(["station_name", "date"]).reset_index(drop=True)

    total     = len(daily)
    reliable  = daily["is_reliable"].sum()
    unreliable = total - reliable

    print(f"  Daily aggregation: {total:,} station-days")
    print(f"    Reliable   (≥{MIN_HOURLY_COVERAGE} hrs): {reliable:,} ({reliable/total*100:.1f}%)")
    print(f"    Unreliable (<{MIN_HOURLY_COVERAGE} hrs): {unreliable:,} ({unreliable/total*100:.1f}%)")

    return daily


# ---------------------------------------------------------------------------
# Step 4 — Add AQI category labels
# ---------------------------------------------------------------------------

def add_aqi_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a human-readable AQI category column based on India's CPCB scale.

    India AQI categories (official CPCB):
      0-50    Good
      51-100  Satisfactory
      101-200 Moderate
      201-300 Poor
      301-400 Very Poor
      401-500 Severe

    This is used for distribution analysis and the dashboard.
    """
    def categorise(aqi):
        if pd.isna(aqi):
            return "Unknown"
        elif aqi <= 50:
            return "Good"
        elif aqi <= 100:
            return "Satisfactory"
        elif aqi <= 200:
            return "Moderate"
        elif aqi <= 300:
            return "Poor"
        elif aqi <= 400:
            return "Very Poor"
        else:
            return "Severe"

    df = df.copy()
    df["aqi_category"] = df["aqi_daily"].apply(categorise)

    # Ordered category for correct sorting in charts
    cat_order = ["Good","Satisfactory","Moderate","Poor","Very Poor","Severe","Unknown"]
    df["aqi_category"] = pd.Categorical(
        df["aqi_category"], categories=cat_order, ordered=True
    )

    print("\n  AQI category distribution (reliable days only):")
    reliable = df[df["is_reliable"]]
    dist = reliable["aqi_category"].value_counts().sort_index()
    total_reliable = len(reliable)
    for cat, count in dist.items():
        bar = "█" * int(count / total_reliable * 40)
        print(f"    {cat:<15s} {count:>5,}  {bar}")

    return df


# ---------------------------------------------------------------------------
# Step 5 — Flag partial years
# ---------------------------------------------------------------------------

def flag_partial_years(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mark station-years with fewer than 300 reliable days as partial.

    Why 300? A full year has 365 days. If a station has fewer than
    300 reliable days in a year, using it for annual comparisons
    would be misleading — you'd be comparing different amounts of
    data across stations and years.

    Partial years are kept in the dataset but flagged so we can
    exclude them from annual trend analysis.
    """
    df = df.copy()
    df["year"] = df["date"].dt.year

    # Count reliable days per station per year
    coverage = (
        df[df["is_reliable"]]
        .groupby(["station_name", "year"])
        .size()
        .reset_index(name="reliable_days")
    )
    coverage["is_partial_year"] = coverage["reliable_days"] < 300

    df = df.merge(coverage[["station_name","year","reliable_days","is_partial_year"]],
                  on=["station_name","year"], how="left")
    df["is_partial_year"] = df["is_partial_year"].fillna(True)  # no data = partial

    partial = coverage[coverage["is_partial_year"]]
    print(f"\n  Partial years flagged: {len(partial)}")
    for _, row in partial.iterrows():
        print(f"    {row['station_name']} {row['year']}: "
              f"{row['reliable_days']} reliable days")

    return df


# ---------------------------------------------------------------------------
# Master cleaning pipeline
# ---------------------------------------------------------------------------

def run_cleaning_pipeline(
    input_path:  str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Run the full cleaning pipeline on the raw parsed AQI data.

    Input  : mumbai_aqi_all_stations.csv  (output of parse_aqi_wide)
    Output : mumbai_aqi_daily_clean.csv   (analysis-ready daily data)
    """
    input_path  = Path(input_path)
    output_path = Path(output_path)

    print("=" * 55)
    print("  CLEANING PIPELINE")
    print("=" * 55)

    # Load
    print("\n[1/5] Loading raw data...")
    df = pd.read_csv(input_path, parse_dates=["datetime"])
    print(f"  Loaded: {len(df):,} rows, {df['station_name'].nunique()} stations")

    # Step 1
    print("\n[2/5] Removing outliers...")
    df = remove_outliers(df)

    # Step 2
    print("\n[3/5] Interpolating short gaps...")
    df = interpolate_short_gaps(df)

    # Step 3
    print("\n[4/5] Aggregating to daily...")
    daily = aggregate_to_daily(df)

    # Step 4
    print("\n[5/5] Adding AQI categories and flagging partial years...")
    daily = add_aqi_category(daily)
    daily = flag_partial_years(daily)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_path, index=False)

    print(f"\n{'='*55}")
    print(f"  OUTPUT: {output_path}")
    print(f"  Shape : {daily.shape}")
    print(f"  Cols  : {list(daily.columns)}")
    print("=" * 55)

    return daily


# ---------------------------------------------------------------------------
# Run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    daily = run_cleaning_pipeline(
        input_path  = "data/processed/mumbai_aqi_all_stations.csv",
        output_path = "data/processed/mumbai_aqi_daily_clean.csv",
    )
