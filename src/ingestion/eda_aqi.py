"""
eda_aqi.py
----------
Exploratory Data Analysis for the Mumbai Urban Intelligence Project.

This script answers the core analytical questions defined in Phase 1:
  - How does Mumbai AQI vary over time?
  - Which stations are consistently worst?
  - What are the seasonal and monthly patterns?
  - How does weather relate to AQI?

Run this script from your project root:
  python src/ingestion/eda_aqi.py

Outputs saved to: outputs/eda_charts/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path("outputs/eda_charts")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Colour palette — consistent across all charts
STATION_COLOURS = {
    "Bandra_MPCB":               "#2196F3",
    "Borivali_East_MPCB":        "#4CAF50",
    "Chakala_Andheri_East_IITM": "#FF9800",
    "Chembur_MPCB":              "#F44336",
    "Colaba_MPCB":               "#9C27B0",
}

AQI_CATEGORY_COLOURS = {
    "Good":         "#00C853",
    "Satisfactory": "#AEEA00",
    "Moderate":     "#FFD600",
    "Poor":         "#FF6D00",
    "Very Poor":    "#DD2C00",
    "Severe":       "#7B0000",
    "Unknown":      "#BDBDBD",
}

MONTH_LABELS = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "font.size":        11,
})


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_data():
    aqi = pd.read_csv(
        "data/processed/mumbai_aqi_daily_clean.csv",
        parse_dates=["date"]
    )
    weather = pd.read_csv(
        "data/processed/mumbai_weather_daily.csv",
        parse_dates=["date"]
    )

    # Use only reliable days for analysis
    aqi_reliable = aqi[aqi["is_reliable"] & ~aqi["is_partial_year"]].copy()

    print(f"AQI reliable days   : {len(aqi_reliable):,}")
    print(f"Weather days        : {len(weather):,}")
    print(f"Stations            : {aqi_reliable['station_name'].nunique()}")
    print(f"Date range          : {aqi_reliable['date'].min().date()} → "
          f"{aqi_reliable['date'].max().date()}")

    return aqi, aqi_reliable, weather


# ---------------------------------------------------------------------------
# Chart 1 — Monthly AQI trend (all stations combined)
# ---------------------------------------------------------------------------

def chart_monthly_trend(aqi_reliable: pd.DataFrame):
    """
    Question answered: How does Mumbai AQI vary month by month?
    """
    df = aqi_reliable.copy()
    df["month"] = df["date"].dt.month

    monthly = df.groupby("month")["aqi_daily"].agg(["mean","std"]).reset_index()

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(monthly["month"], monthly["mean"],
           color="#2196F3", alpha=0.8, label="Mean AQI")

    # Error bars show variability
    ax.errorbar(monthly["month"], monthly["mean"],
                yerr=monthly["std"], fmt="none",
                color="#0D47A1", capsize=4, linewidth=1.5)

    # AQI threshold lines
    ax.axhline(100, color="#AEEA00", linewidth=1.5,
               linestyle="--", label="Satisfactory (100)")
    ax.axhline(200, color="#FFD600", linewidth=1.5,
               linestyle="--", label="Moderate (200)")

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Daily AQI")
    ax.set_title("Mumbai Monthly AQI Pattern (All Stations, 2017–2023)",
                 fontweight="bold", pad=15)
    ax.legend(loc="upper right")
    ax.set_ylim(0, 280)

    # Annotate monsoon
    ax.axvspan(6, 9, alpha=0.08, color="blue", label="_Monsoon")
    ax.text(7.5, 250, "Monsoon\n(Jun–Sep)", ha="center",
            color="blue", fontsize=9, alpha=0.7)

    plt.tight_layout()
    path = OUTPUT_DIR / "01_monthly_aqi_trend.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Chart 2 — Station comparison (box plot)
# ---------------------------------------------------------------------------

def chart_station_comparison(aqi_reliable: pd.DataFrame):
    """
    Question answered: Which stations have consistently higher AQI?
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    stations = sorted(aqi_reliable["station_name"].unique())
    data_by_station = [
        aqi_reliable[aqi_reliable["station_name"] == s]["aqi_daily"].dropna()
        for s in stations
    ]

    bp = ax.boxplot(data_by_station, patch_artist=True, notch=False)

    colours = [STATION_COLOURS.get(s, "#607D8B") for s in stations]
    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.7)

    # Median lines black
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(2)

    short_names = [s.replace("_MPCB","").replace("_IITM","").replace("_"," ")
                   for s in stations]
    ax.set_xticklabels(short_names, rotation=15, ha="right")
    ax.set_ylabel("Daily AQI")
    ax.set_title("AQI Distribution by Monitoring Station (Reliable Days Only)",
                 fontweight="bold", pad=15)

    ax.axhline(100, color="gray", linewidth=1, linestyle="--", alpha=0.5)
    ax.axhline(200, color="gray", linewidth=1, linestyle="--", alpha=0.5)
    ax.text(len(stations) + 0.4, 102, "100", fontsize=8, color="gray")
    ax.text(len(stations) + 0.4, 202, "200", fontsize=8, color="gray")

    plt.tight_layout()
    path = OUTPUT_DIR / "02_station_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Chart 3 — Seasonal heatmap (month × year)
# ---------------------------------------------------------------------------

def chart_seasonal_heatmap(aqi_reliable: pd.DataFrame):
    """
    Question answered: Are seasonal patterns consistent across years?
    """
    df = aqi_reliable.copy()
    df["month"] = df["date"].dt.month
    df["year"]  = df["date"].dt.year

    pivot = df.groupby(["year","month"])["aqi_daily"].mean().unstack()

    fig, ax = plt.subplots(figsize=(13, 5))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="RdYlGn_r",      # red = high AQI (bad), green = low (good)
        annot=True,
        fmt=".0f",
        linewidths=0.5,
        cbar_kws={"label": "Average AQI"},
        vmin=50, vmax=220,
    )
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_ylabel("Year")
    ax.set_xlabel("Month")
    ax.set_title("Mumbai AQI Heatmap — Month × Year (All Stations Combined)",
                 fontweight="bold", pad=15)

    plt.tight_layout()
    path = OUTPUT_DIR / "03_seasonal_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Chart 4 — AQI category distribution per station
# ---------------------------------------------------------------------------

def chart_category_distribution(aqi_reliable: pd.DataFrame):
    """
    Question answered: What proportion of days fall in each AQI category?
    """
    cats = ["Good","Satisfactory","Moderate","Poor","Very Poor","Severe"]

    fig, ax = plt.subplots(figsize=(13, 6))

    stations = sorted(aqi_reliable["station_name"].unique())
    x        = np.arange(len(stations))
    bar_w    = 0.13
    bottom   = np.zeros(len(stations))

    for i, cat in enumerate(cats):
        counts = []
        for s in stations:
            total = len(aqi_reliable[aqi_reliable["station_name"] == s])
            cat_n = len(aqi_reliable[
                (aqi_reliable["station_name"] == s) &
                (aqi_reliable["aqi_category"] == cat)
            ])
            counts.append(cat_n / total * 100 if total > 0 else 0)

        ax.bar(x, counts, bottom=bottom,
               label=cat, color=AQI_CATEGORY_COLOURS[cat], width=0.6)
        bottom += np.array(counts)

    short_names = [s.replace("_MPCB","").replace("_IITM","").replace("_"," ")
                   for s in stations]
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=15, ha="right")
    ax.set_ylabel("% of Reliable Days")
    ax.set_title("AQI Category Distribution by Station",
                 fontweight="bold", pad=15)
    ax.legend(loc="upper right", bbox_to_anchor=(1.13, 1))
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())

    plt.tight_layout()
    path = OUTPUT_DIR / "04_category_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Chart 5 — Weather vs AQI scatter (rainfall, humidity, wind)
# ---------------------------------------------------------------------------

def chart_weather_vs_aqi(aqi_reliable: pd.DataFrame, weather: pd.DataFrame):
    """
    Question answered: How are weather variables associated with AQI?

    IMPORTANT: These are associations, not causal effects.
    We label them clearly as such.
    """
    # Join on date — use Bandra as anchor (most complete station)
    bandra = aqi_reliable[aqi_reliable["station_name"] == "Bandra_MPCB"].copy()
    merged = bandra.merge(weather, on="date", how="inner")

    if len(merged) < 50:
        print("  Skipping weather chart — insufficient merged rows")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    weather_vars = [
        ("rainfall_mm",    "Rainfall (mm/day)",    "#2196F3"),
        ("humidity_pct",   "Humidity (%)",          "#00BCD4"),
        ("wind_speed_kmh", "Wind Speed (km/h)",     "#607D8B"),
    ]

    for ax, (col, label, colour) in zip(axes, weather_vars):
        ax.scatter(merged[col], merged["aqi_daily"],
                   alpha=0.3, s=12, color=colour)

        # Trend line
        valid = merged[[col, "aqi_daily"]].dropna()
        if len(valid) > 10:
            z = np.polyfit(valid[col], valid["aqi_daily"], 1)
            p = np.poly1d(z)
            xs = np.linspace(valid[col].min(), valid[col].max(), 100)
            ax.plot(xs, p(xs), color="red", linewidth=1.5, alpha=0.8)

            corr = valid[col].corr(valid["aqi_daily"])
            ax.set_title(f"{label}\nr = {corr:.2f} (association only)",
                         fontsize=10)
        else:
            ax.set_title(label, fontsize=10)

        ax.set_xlabel(label)
        ax.set_ylabel("Daily AQI")

    fig.suptitle(
        "Weather Variables vs AQI — Bandra MPCB\n"
        "(Correlation shown is association, not causation)",
        fontweight="bold", y=1.02
    )

    plt.tight_layout()
    path = OUTPUT_DIR / "05_weather_vs_aqi.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Chart 6 — Yearly trend (mean AQI per year, reliable full years only)
# ---------------------------------------------------------------------------

def chart_yearly_trend(aqi_reliable: pd.DataFrame):
    """
    Question answered: Is Mumbai's AQI improving or worsening over time?
    Only full years (not flagged as partial) are used.
    """
    df = aqi_reliable[~aqi_reliable["is_partial_year"]].copy()

    yearly = (
        df.groupby(["year","station_name"])["aqi_daily"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    for station in yearly["station_name"].unique():
        sub = yearly[yearly["station_name"] == station]
        colour = STATION_COLOURS.get(station, "#607D8B")
        short  = station.replace("_MPCB","").replace("_IITM","").replace("_"," ")
        ax.plot(sub["year"], sub["aqi_daily"],
                marker="o", linewidth=2, color=colour, label=short)

    ax.set_xlabel("Year")
    ax.set_ylabel("Mean Annual AQI")
    ax.set_title("Yearly AQI Trend by Station (Full Years Only)",
                 fontweight="bold", pad=15)
    ax.legend(loc="upper right")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_ylim(0, 220)

    plt.tight_layout()
    path = OUTPUT_DIR / "06_yearly_trend.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Summary stats — printed to console
# ---------------------------------------------------------------------------

def print_summary_stats(aqi_reliable: pd.DataFrame):
    print("\n" + "="*55)
    print("  KEY FINDINGS")
    print("="*55)

    # Worst month
    aqi_reliable["month"] = aqi_reliable["date"].dt.month
    monthly_avg = aqi_reliable.groupby("month")["aqi_daily"].mean()
    worst_month  = MONTH_LABELS[monthly_avg.idxmax() - 1]
    best_month   = MONTH_LABELS[monthly_avg.idxmin() - 1]
    print(f"  Worst avg AQI month : {worst_month} "
          f"({monthly_avg.max():.0f})")
    print(f"  Best  avg AQI month : {best_month} "
          f"({monthly_avg.min():.0f})")

    # Worst station
    station_avg = aqi_reliable.groupby("station_name")["aqi_daily"].mean()
    worst_station = station_avg.idxmax()
    best_station  = station_avg.idxmin()
    print(f"  Worst avg station   : {worst_station} "
          f"({station_avg.max():.0f})")
    print(f"  Best  avg station   : {best_station} "
          f"({station_avg.min():.0f})")

    # % days in Poor or worse
    bad_days = aqi_reliable[
        aqi_reliable["aqi_category"].isin(["Poor","Very Poor","Severe"])
    ]
    pct_bad = len(bad_days) / len(aqi_reliable) * 100
    print(f"  Days Poor or worse  : {pct_bad:.1f}%")

    print("="*55)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading data...")
    aqi, aqi_reliable, weather = load_data()

    print("\nGenerating charts...")
    chart_monthly_trend(aqi_reliable)
    chart_station_comparison(aqi_reliable)
    chart_seasonal_heatmap(aqi_reliable)
    chart_category_distribution(aqi_reliable)
    chart_weather_vs_aqi(aqi_reliable, weather)
    chart_yearly_trend(aqi_reliable)

    print_summary_stats(aqi_reliable)

    print(f"\nAll charts saved to: outputs/eda_charts/")
    print("Open each PNG to review.")
