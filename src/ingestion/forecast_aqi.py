"""
forecast_aqi.py
---------------
Time-series forecasting for Mumbai AQI — Bandra MPCB station.

WHY WE NEED A BASELINE FIRST:
  Before building any model, we need something to beat.
  A baseline is the simplest possible prediction — if your
  fancy model can't beat a naive guess, it's useless.

  Our baseline: "Tomorrow's AQI = same day last year"
  This is called a Seasonal Naive forecast.

MODELS WE BUILD:
  1. Seasonal Naive baseline  (benchmark)
  2. ARIMA                    (your existing experience)

VALIDATION APPROACH:
  We use time-series split — NEVER random train/test split.
  
  Why? Because AQI on Jan 1 2023 is NOT independent of
  Dec 31 2022. Randomly splitting would let the model
  "see the future" during training, making results look
  better than they really are. That's data leakage.

  Our split:
    Train : 2018–2021  (4 years)
    Test  : 2022–2023  (2 years, held out completely)

METRICS:
  MAE  — Mean Absolute Error (average error in AQI units)
  RMSE — Root Mean Square Error (penalises large errors more)
"""

import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

warnings.filterwarnings("ignore")   # suppress statsmodels convergence warnings

OUTPUT_DIR = Path("outputs/forecast_charts")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Load and prepare Bandra data
# ---------------------------------------------------------------------------

def prepare_bandra_series() -> pd.Series:
    """
    Load clean daily AQI for Bandra MPCB and return as a time series.

    We use only Bandra because:
      - Longest data coverage
      - Most complete (fewest partial years)
      - Consistent station — no operator changes

    Missing days after cleaning are forward-filled with a 3-day
    limit so ARIMA doesn't choke on NaN gaps.
    """
    df = pd.read_csv(
        "data/processed/mumbai_aqi_daily_clean.csv",
        parse_dates=["date"]
    )

    bandra = (
        df[
            (df["station_name"] == "Colaba_MPCB") &
            (df["is_reliable"])
        ]
        [["date", "aqi_daily"]]
        .set_index("date")
        .sort_index()
    )

    # Reindex to a complete daily date range — fills any date gaps with NaN
    full_range = pd.date_range(
        bandra.index.min(), bandra.index.max(), freq="D"
    )
    bandra = bandra.reindex(full_range)

    # Forward fill short gaps only (max 3 days)
    bandra["aqi_daily"] = bandra["aqi_daily"].ffill(limit=3)

    # Drop any remaining NaN at start/end
    bandra = bandra["aqi_daily"].dropna()

    print(f"  Bandra series: {len(bandra)} days")
    print(f"  Range: {bandra.index.min().date()} → {bandra.index.max().date()}")
    print(f"  Mean AQI : {bandra.mean():.1f}")
    print(f"  Std  AQI : {bandra.std():.1f}")

    return bandra


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def train_test_split_ts(series: pd.Series):
    """
    Split time series into train and test sets.
    Test set = last 2 years. Train = everything before.
    """
    test_start = pd.Timestamp("2022-01-01")

    train = series[series.index < test_start]
    test  = series[series.index >= test_start]

    print(f"\n  Train: {train.index.min().date()} → {train.index.max().date()} "
          f"({len(train)} days)")
    print(f"  Test : {test.index.min().date()} → {test.index.max().date()} "
          f"({len(test)} days)")

    return train, test


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def evaluate(actual: pd.Series, predicted: pd.Series, model_name: str) -> dict:
    """
    Compute MAE and RMSE for a forecast vs actuals.

    MAE  = average absolute error in AQI units
           "On average the model is off by X AQI points"

    RMSE = penalises large errors more than MAE
           Useful for catching occasional very bad forecasts
    """
    # Align on common index
    common = actual.index.intersection(predicted.index)
    a = actual.loc[common].dropna()
    p = predicted.loc[common].dropna()
    common2 = a.index.intersection(p.index)
    a, p = a.loc[common2], p.loc[common2]

    mae  = np.mean(np.abs(a - p))
    rmse = np.sqrt(np.mean((a - p) ** 2))

    print(f"\n  [{model_name}]")
    print(f"    MAE  : {mae:.1f} AQI points")
    print(f"    RMSE : {rmse:.1f} AQI points")

    return {"model": model_name, "MAE": round(mae, 1), "RMSE": round(rmse, 1)}


# ---------------------------------------------------------------------------
# Model 1 — Seasonal Naive Baseline
# ---------------------------------------------------------------------------

def seasonal_naive_forecast(train: pd.Series, test: pd.Series) -> pd.Series:
    """
    Seasonal Naive: predict each day's AQI = same day one year ago.

    Why this is a strong baseline for AQI:
      AQI has clear yearly seasonality (monsoon/winter cycles).
      "Same day last year" captures that cycle with zero complexity.
      If ARIMA can't beat this, the extra complexity isn't justified.
    """
    predictions = {}
    for date in test.index:
        last_year = date - pd.DateOffset(years=1)
        # Look for same day last year in training data
        if last_year in train.index:
            predictions[date] = train[last_year]
        else:
            # Fallback: use ±3 day window average from last year
            window = pd.date_range(
                last_year - pd.Timedelta(days=3),
                last_year + pd.Timedelta(days=3)
            )
            vals = train[train.index.isin(window)]
            predictions[date] = vals.mean() if len(vals) > 0 else train.mean()

    return pd.Series(predictions)


# ---------------------------------------------------------------------------
# Model 2 — ARIMA
# ---------------------------------------------------------------------------

def arima_forecast(train: pd.Series, test: pd.Series) -> pd.Series:
    """
    ARIMA model for AQI forecasting.

    What ARIMA does:
      AR (AutoRegressive)  — today's AQI depends on recent past values
      I  (Integrated)      — differencing to make the series stationary
      MA (Moving Average)  — accounts for recent forecast errors

    Order (p,d,q) = (2,1,2):
      p=2 → use last 2 days' AQI values
      d=1 → difference once (removes trend)
      q=2 → use last 2 forecast errors

    We use a rolling forecast: refit the model every 30 days
    as new actual data becomes available. This is realistic —
    a real system would update its model regularly.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        print("  statsmodels not installed. Run: pip install statsmodels")
        return pd.Series(dtype=float)

    predictions = {}
    history     = train.copy()

    # Rolling forecast in 30-day chunks
    test_dates = test.index.tolist()
    chunk_size = 30

    print(f"  Running ARIMA rolling forecast ({len(test_dates)} days)...")

    for i in range(0, len(test_dates), chunk_size):
        chunk = test_dates[i : i + chunk_size]

        try:
            model  = ARIMA(history, order=(2, 1, 2))
            fitted = model.fit()
            fcast  = fitted.forecast(steps=len(chunk))

            for date, val in zip(chunk, fcast):
                # Clip to valid AQI range
                predictions[date] = float(np.clip(val, 0, 500))

            # Add actual test values to history for next chunk
            for date in chunk:
                if date in test.index:
                    history[date] = test[date]

        except Exception as e:
            # If model fails for a chunk, fall back to last known value
            for date in chunk:
                predictions[date] = float(history.iloc[-1])

        if (i // chunk_size) % 3 == 0:
            print(f"    ... processed {min(i+chunk_size, len(test_dates))}"
                  f"/{len(test_dates)} days")

    return pd.Series(predictions)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_forecast_comparison(
    train: pd.Series,
    test: pd.Series,
    naive_pred: pd.Series,
    arima_pred: pd.Series,
    metrics: list,
):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # ── Top: full series + forecasts ────────────────────────────────────────
    ax = axes[0]
    # Show last 6 months of training for context
    train_tail = train[train.index >= train.index.max() - pd.Timedelta(days=180)]
    ax.plot(train_tail.index, train_tail.values,
            color="gray", linewidth=1, alpha=0.7, label="Training data")
    ax.plot(test.index, test.values,
            color="black", linewidth=1.5, label="Actual (test)")
    ax.plot(naive_pred.index, naive_pred.values,
            color="#FF9800", linewidth=1.5,
            linestyle="--", label="Seasonal Naive", alpha=0.9)
    if len(arima_pred) > 0:
        ax.plot(arima_pred.index, arima_pred.values,
                color="#2196F3", linewidth=1.5,
                label="ARIMA (2,1,2)", alpha=0.9)

    ax.axvline(test.index.min(), color="red", linewidth=1,
               linestyle=":", alpha=0.7, label="Train/Test split")
    ax.set_title("Mumbai AQI Forecast — Bandra MPCB (2022–2023 Test Period)",
                 fontweight="bold", pad=12)
    ax.set_ylabel("Daily AQI")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 350)

    # ── Bottom: model comparison bar chart ──────────────────────────────────
    ax2 = axes[1]
    models = [m["model"] for m in metrics]
    maes   = [m["MAE"]   for m in metrics]
    rmses  = [m["RMSE"]  for m in metrics]

    x     = np.arange(len(models))
    width = 0.35
    ax2.bar(x - width/2, maes,  width, label="MAE",  color="#2196F3", alpha=0.8)
    ax2.bar(x + width/2, rmses, width, label="RMSE", color="#F44336", alpha=0.8)

    for i, (mae, rmse) in enumerate(zip(maes, rmses)):
        ax2.text(i - width/2, mae  + 1, f"{mae:.1f}",  ha="center", fontsize=10)
        ax2.text(i + width/2, rmse + 1, f"{rmse:.1f}", ha="center", fontsize=10)

    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylabel("Error (AQI points)")
    ax2.set_title("Model Comparison — Lower is Better",
                  fontweight="bold", pad=12)
    ax2.legend()

    plt.tight_layout()
    path = OUTPUT_DIR / "07_forecast_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("  FORECASTING PIPELINE — BANDRA MPCB")
    print("=" * 55)

    print("\n[1] Preparing data...")
    series = prepare_bandra_series()

    print("\n[2] Splitting train/test...")
    train, test = train_test_split_ts(series)

    print("\n[3] Running Seasonal Naive baseline...")
    naive_pred = seasonal_naive_forecast(train, test)

    print("\n[4] Running ARIMA model...")
    arima_pred = arima_forecast(train, test)

    print("\n[5] Evaluating models...")
    metrics = []
    metrics.append(evaluate(test, naive_pred, "Seasonal Naive"))
    if len(arima_pred) > 0:
        metrics.append(evaluate(test, arima_pred, "ARIMA (2,1,2)"))

    print("\n[6] Plotting...")
    plot_forecast_comparison(train, test, naive_pred, arima_pred, metrics)

    # Save metrics
    pd.DataFrame(metrics).to_csv(
        "outputs/forecast_charts/model_metrics.csv", index=False
    )

    print("\n" + "="*55)
    print("  FORECASTING COMPLETE")
    print("  Results in: outputs/forecast_charts/")
    print("="*55)
