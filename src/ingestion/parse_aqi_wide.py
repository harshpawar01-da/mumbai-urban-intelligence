"""
parse_aqi_wide.py
-----------------
Ingestion parser for Mumbai AQI data (Format A: 2017-2023).

Source format: Wide pivoted calendar CSV from data.opencity.in
  - Each file = one monitoring station
  - Each month = a block with a header row (e.g. "January-2017")
  - Rows = days (1-31), Columns = hours (00:00 to 23:00)
  - Values = AQI readings (float, or empty if missing)

Output: Clean long-format DataFrame with one row per hourly reading.

Columns produced:
  datetime     : pandas Timestamp (hourly, local IST)
  station_name : string  (passed in by caller)
  pollutant    : string  (always "AQI" for this format)
  value        : float   (AQI reading, NaN if missing)
  is_missing   : bool    (True if the original cell was empty)
  year         : int
  month        : int
  day          : int
  hour         : int
"""

import re
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HOURS = [f"{h:02d}:00:00" for h in range(24)]   # 00:00:00 … 23:00:00

MONTH_MAP = {
    "january": 1,  "february": 2,  "march": 3,
    "april": 4,    "may": 5,       "june": 6,
    "july": 7,     "august": 8,    "september": 9,
    "october": 10, "november": 11, "december": 12,
}

# Regex that matches a month-header line, e.g. "January-2017"
MONTH_HEADER_RE = re.compile(
    r"^(January|February|March|April|May|June|July|"
    r"August|September|October|November|December)-(\d{4})$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_value(raw: str):
    """
    Convert a raw cell string to float.
    Returns (value: float|None, is_missing: bool).
    """
    s = raw.strip()
    if s == "" or s.lower() == "nan":
        return None, True
    try:
        return float(s), False
    except ValueError:
        return None, True


def _read_raw_lines(filepath: Path) -> list[str]:
    """Read file, strip trailing whitespace, skip the first metadata line."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    # Line 0 is always "Year,<year>" — discard it
    return [ln.rstrip("\n\r") for ln in lines[1:]]


def _is_month_header(line: str) -> re.Match | None:
    """Return regex match if line starts a new month block, else None."""
    # The header row looks like:  "January-2017,00:00:00,01:00:00,..."
    # We only care about the first token before the first comma.
    first_token = line.split(",")[0].strip()
    return MONTH_HEADER_RE.match(first_token)


def _is_blank(line: str) -> bool:
    return line.strip().strip('"') == ""


# ---------------------------------------------------------------------------
# Core parser
# ---------------------------------------------------------------------------

def parse_station_file(
    filepath: str | Path,
    station_name: str,
    pollutant: str = "AQI",
) -> pd.DataFrame:
    """
    Parse one wide-format CSV file and return a clean long-format DataFrame.

    Parameters
    ----------
    filepath     : path to the CSV file
    station_name : human-readable station label (e.g. "Bandra_MPCB")
    pollutant    : label for the measured quantity (default "AQI")

    Returns
    -------
    pd.DataFrame with columns:
        datetime, station_name, pollutant, value, is_missing,
        year, month, day, hour
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    lines = _read_raw_lines(filepath)

    records = []
    current_year = None
    current_month_num = None

    for line in lines:
        # ── Skip blank separator lines ──────────────────────────────────────
        if _is_blank(line):
            continue

        # ── Detect month header ─────────────────────────────────────────────
        match = _is_month_header(line)
        if match:
            month_name = match.group(1).lower()
            current_year = int(match.group(2))
            current_month_num = MONTH_MAP[month_name]
            continue          # the header row itself has no data

        # ── Data row ────────────────────────────────────────────────────────
        if current_month_num is None:
            continue          # haven't hit first month header yet

        parts = line.split(",")
        # First token = day number (1-31)
        try:
            day = int(parts[0].strip())
        except (ValueError, IndexError):
            continue          # malformed row — skip

        # Remaining tokens = 24 hourly values (some may be empty)
        hour_values = parts[1:]   # up to 24 elements

        for hour_idx, raw in enumerate(hour_values):
            if hour_idx >= 24:
                break          # ignore any extra columns

            value, is_missing = _parse_value(raw)

            # Build the datetime — catch impossible dates (e.g. Feb 30)
            try:
                dt = pd.Timestamp(
                    year=current_year,
                    month=current_month_num,
                    day=day,
                    hour=hour_idx,
                )
            except ValueError:
                continue       # invalid date (e.g. Feb 30) — skip

            records.append({
                "datetime":     dt,
                "station_name": station_name,
                "pollutant":    pollutant,
                "value":        value,
                "is_missing":   is_missing,
                "year":         current_year,
                "month":        current_month_num,
                "day":          day,
                "hour":         hour_idx,
            })

    if not records:
        raise ValueError(f"No data records parsed from {filepath}. Check file format.")

    df = pd.DataFrame(records)
    df = df.sort_values("datetime").reset_index(drop=True)

    # Cast types explicitly
    df["value"]      = pd.to_numeric(df["value"], errors="coerce")
    df["is_missing"] = df["is_missing"].astype(bool)
    df["year"]       = df["year"].astype(int)
    df["month"]      = df["month"].astype(int)
    df["day"]        = df["day"].astype(int)
    df["hour"]       = df["hour"].astype(int)

    return df


# ---------------------------------------------------------------------------
# Batch loader: process multiple station files at once
# ---------------------------------------------------------------------------

def load_all_stations(
    file_map: dict[str, str | Path],
    pollutant: str = "AQI",
) -> pd.DataFrame:
    """
    Load and combine multiple station files.

    Parameters
    ----------
    file_map : dict mapping station_name → filepath
               e.g. {"Bandra_MPCB": "data/raw/bandra_mpcb_2017_23.csv",
                     "Colaba_MPCB": "data/raw/colaba_mpcb_2017_23.csv"}
    pollutant : label applied to all files (default "AQI")

    Returns
    -------
    Combined long-format DataFrame for all stations, sorted by
    (station_name, datetime).
    """
    frames = []
    for station_name, filepath in file_map.items():
        print(f"  Parsing: {station_name} ← {filepath}")
        try:
            df = parse_station_file(filepath, station_name, pollutant)
            frames.append(df)
            total     = len(df)
            missing   = df["is_missing"].sum()
            pct       = missing / total * 100
            print(f"    ✓  {total:,} hourly slots | {missing:,} missing ({pct:.1f}%)")
        except Exception as exc:
            print(f"    ✗  ERROR: {exc}")

    if not frames:
        raise RuntimeError("No station files were successfully parsed.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["station_name", "datetime"]).reset_index(drop=True)
    return combined


# ---------------------------------------------------------------------------
# Quick validation report
# ---------------------------------------------------------------------------

def validate(df: pd.DataFrame) -> None:
    """Print a human-readable quality report for a parsed DataFrame."""
    print("\n" + "=" * 55)
    print("  VALIDATION REPORT")
    print("=" * 55)
    print(f"  Total rows        : {len(df):,}")
    print(f"  Stations          : {df['station_name'].nunique()}")
    print(f"  Date range        : {df['datetime'].min()} → {df['datetime'].max()}")
    print(f"  Missing readings  : {df['is_missing'].sum():,} "
          f"({df['is_missing'].mean()*100:.1f}%)")
    print(f"  Value range       : {df['value'].min():.0f} – {df['value'].max():.0f}")
    print()
    print("  Missing % by station:")
    summary = (
        df.groupby("station_name")["is_missing"]
        .agg(["sum", "count"])
        .assign(pct=lambda x: x["sum"] / x["count"] * 100)
        .rename(columns={"sum": "missing", "count": "total"})
    )
    for station, row in summary.iterrows():
        print(f"    {station:<30s}  {row['missing']:>6,.0f} / {row['total']:>6,.0f}  "
              f"({row['pct']:>5.1f}% missing)")
    print("=" * 55 + "\n")
